// The light that leaves each hit towards the eye, and the next ray of the path.
#include "slots.slang"
#include "bake.slang"
#include "edges.slang"
#include "screen_rim.slang"
#ifndef FUSE_AIR_UP
#define FUSE_AIR_UP 0
#endif
#if FUSE_AIR_UP
#include "fog.slang"
#endif
#if FILM_LIGHT
#include "film_light.slang"
#endif
StructuredBuffer<Hit> hits;
StructuredBuffer<Shown> shown;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Spot> spots;
StructuredBuffer<Ray> asked;
StructuredBuffer<uint> free;
StructuredBuffer<Pick> picks;
StructuredBuffer<float3> baked;
#if FUSE_AIR_UP
StructuredBuffer<float4> half_veil;
StructuredBuffer<float> half_depth;
#if SHAFTS
StructuredBuffer<float4> half_hidden;
StructuredBuffer<float> half_shone;
RWStructuredBuffer<float4> hidden_light;
RWStructuredBuffer<float> shone_light;
#endif
#endif
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float> share;
RWStructuredBuffer<float3> bounced;     // the part of `light` that soften.slang may smooth
RWStructuredBuffer<float4> dull;        // colour of the first face; w: how much of the path went on from it as from a matte one
RWStructuredBuffer<float4> front;       // w above 0: the camera sees a mirror, so rough, less for what is close to it; the light up to there. The rest came by way of it

float3 leaves(Hit h, Shown s, Skin k, float3 view, float lit, float3 way, uint index, float3 colour)
{
#if FILM_LIGHT
    Light l = { way, index, colour };
    return film_light(h, s.surface, view, lit, l, moment_here());
#else
    return lit > 0.0 ? surface_light(k, way, view) * colour : float3(0.0);
#endif
}

// Smooth things show a far light as bright as `glint` says, by its fourth power so that equal steps look equal; on rough ones it is only a sheen, and stays.
// Ripples too far to be seen count as roughness; where a light is not to glint, water stays a mirror all the same.
static const float SMOOTH = 0.24;
float mirror_shows(Far l, float roughness) { return lerp(l.glint * l.glint * l.glint * l.glint, 1.0, smoothstep(0.25, 0.45, roughness)); }

// How much of the mirrored light of a lamp is counted from here; the rest is seen by the next ray.
float from_here(float roughness) { return smoothstep(0.25, 0.45, roughness); }

// Chosen, not calculated: clear shapes of light, and a line along the outlines that face the light.
float3 drawn(Far l, Skin k, float3 view, float3 way, float3 light, inout float3 colour)
{
    float nl = saturate(dot(k.normal, way));
    if (l.shape > 0.0) colour *= lerp(1.0, 0.8 * smoothstep(0.08, 0.42, nl) / max(nl, 0.02), l.shape);
    if (l.draw <= 0.0) return float3(0.0);
    float side = 1.0 - saturate(dot(k.normal, view));
    return light * (from_here(k.roughness) * l.draw * smoothstep(1.0 - l.draw_wide, 1.0, side) * saturate(3.0 * nl)) * (0.25 + k.colour);
}

// The edges of a stone catch light from behind it, also on its dark side: a thin line where a face ends towards the light.
// Chosen, not calculated, like `drawn`: no shadow ray asks for it.
float3 edge_light(Far l, Hit h, Skin k, float3 view, float pixel)
{
    if (l.edges <= 0.0 || l.strength <= 0.0 || h.row == NO_PIECE) return float3(0.0);
    PieceRest r = restOf(h.row);
    float3 p = r.anchor_place + rotate(r.anchor_turn, h.pattern_point), half_size = 0.5 * r.full_size, q = half_size - abs(p);
    uint face = q.x <= q.y && q.x <= q.z ? 0 : q.y <= q.z ? 1 : 2, a = (face + 1) % 3, b = (face + 2) % 3;
    uint2 shape = shape_at(h.row);
    uint mine = shape.y == 0 ? 0 : shape_own(shape, p, half_size);
    float4 own = shape.y == 0 ? float4(0.0) : shape_face(shape, mine, half_size);
    float wide = max(l.edge_wide, 1.2 * pixel), thin = l.edge_wide / wide;
    // stone breaks: the line comes and goes
    float worn = 0.55 + 0.9 * smooth_noise((h.pattern_point + h.pattern_offset) / 0.22, 941).height;
    float sum = 0.0;
    for (uint i = 0; i < (shape.y == 0 ? 2 : shape.y); i++)
    {
        float far;
        float3 beyond = float3(0.0);
        if (shape.y == 0)
        {
            uint side = i == 0 ? a : b;
            far = max(q[side], 0.0);
            beyond[side] = p[side] < 0.0 ? -1.0 : 1.0;
        }
        else
        {
            if (!shape_ends(shape, mine, i)) continue;
            float4 other = shape_face(shape, i, half_size);
            far = shape_edge(own, other, p);
            beyond = other.xyz;
        }
        float line = 1.0 - smoothstep(0.35 * wide, wide, far);
        if (line <= 0.0) continue;
        beyond = rotate(h.turn, rotateBack(r.anchor_turn, beyond));
        sum = max(sum, line * smoothstep(-0.15, 0.75, dot(beyond, way_of(l))));
    }
    // the light creeps around a form: strong where it turns away from the eye, little in the middle of its dark side
    float to_light = dot(h.normal, way_of(l));
    float around = lerp(0.12, 1.0, smoothstep(-1.0, 0.1, to_light));
    // a face in the light needs no line, and the inside of a joint is no edge
    sum *= (1.0 - smoothstep(0.1, 0.5, to_light)) * smoothstep(0.03, 0.22, dot(h.normal, view));
    return far_light(l, h.place) * (l.edges * thin * sum * around * around * saturate(worn) * from_here(k.roughness)) * (0.25 + k.colour);
}

// Rough or diffuse indirect paths may be capped to suppress isolated bright samples.
float3 clamp_bright(float3 c, float most)
{
    float b = max(c.r, max(c.g, c.b));
    return b > most ? c * (most / b) : c;
}

float3 no_dot(float3 c, float most, bool scattered)
{
    float b = max(c.r, max(c.g, c.b));
    return frame.bounce > 0 && scattered && b > most ? c * (most / b) : c;
}

#if FINAL_RULES_TWO
float path_pdf(float pdf, bool scattered)
{
    return asfloat(asuint(pdf) | (scattered ? 0x80000000u : 0u));
}
#endif

void shine_on(uint at, float3 c)
{
    light[at] += c;
    if (frame.softens != 0) bounced[at] += c * dull[at].w;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    if (slot_empty(id.xy)) return;
    uint2 pixel = pixel_of(id.xy);
    uint at = index_of(id.xy), first = at * frame.places;
    if (rays[at].farthest <= 0.0) return;
    Ray ray = rays[at];
    ray.travelled = abs(ray.travelled);
    Path path = paths[at];
#if FINAL_RULES_TWO
    // Keep the flag even across clear transmission, where the PDF is zero.
    bool scattered = (asuint(path.last) >> 31u) != 0u;
    path.last = abs(path.last);
#else
    const bool scattered = true;
#endif
    running = runs(path.soft);
    path.soft = abs(path.soft);
    LookStage st = stage[0];
    Hit h = hits[at];
    rays[at].farthest = 0.0;
#if FUSE_AIR_UP
    // Depth-aware bilateral upsample of half-res air.fog + shafts fused into bounce-0 light:
    // reuses hits/rays/paths/light already in registers, eliminating the redundant full-res air_up pass.
    {
        float limit = h.distance >= 0.0 ? min(h.distance, st.fog.far) : st.fog.far;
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
        float3 air_sum, air_hidden = float3(0.0);
        float air_left, air_shone = 0.0;
        if (best_wd >= 0.15 && w_sum >= 1e-4)
        {
            float inv = 1.0 / w_sum;
            air_sum = veil_acc.rgb * inv;
            air_left = saturate(veil_acc.w * inv);
            air_hidden = hidden_acc * inv;
            air_shone = shone_acc * inv;
        }
        else
        {
            fog_even_fallback(st, ray, limit, shafts, air_sum, air_left, air_shone);
        }
#if SHAFTS
        if (shafts)
        {
            hidden_light[at] = float4(air_hidden, limit);
            shone_light[at] = air_shone;
        }
#endif
        light[at] += path.carry * air_sum;
        path.carry *= air_left;
        path.shine *= air_left;
    }
#endif
    Far far_lights[2] = { st.key, st.rim };
    if (st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5) far_lights[1].strength = 0.0;

    // a rough mirror shows a thing close to it sharply, and one far away as blurred as the sky
    if (frame.calms != 0 && frame.bounce == 1 && front[at].w > 0.0 && h.distance >= 0.0)
        front[at].w = max(front[at].w * sqrt(h.distance / (ray.travelled + h.distance)), 1e-4);

    if (h.distance < 0.0)
    {
        // the disc is seen, and mirrored; its light on dull faces is that of the key
        float3 c = path.carry * (sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way)) + path.shine * moon_disc(st.moon, ray.way);
        for (uint i = 0; i < 2 && path.last > 0.0; i++)
        {
            Far l = far_lights[i];
            float cone = cone_of(l);
            if (l.strength <= 0.0 || dot(ray.way, way_of(l)) < cone) continue;
            float other = 1.0 / solid(cone);
            c += path.carry * far_light(l, ray.from) * (mirror_shows(l, path.soft) * PI * other * path.last * path.last / (path.last * path.last + other * other));
        }
        // dull faces also get the light from everywhere, where nothing stands before it
        if (path.last > 0.0) c += (path.carry - path.shine) * st.sky.fill * lerp(1.0, 0.5 + 0.5 * ray.way.z, st.sky.fill_up);
        shine_on(at, no_dot(c, st.sampling.dots, scattered));
        return;
    }

    Shown s = shown[at];
#if LIGHT_VIEW
    s.surface = { float3(0.18), 1.0, s.surface.normal, 0.0, float3(0.0), 0.0, 0.0 };
    h.colour = float3(1.0);
    s.is_lamp = 0u;
#endif
    float3 view = -ray.way;
    // what is seen only in a dull surface may be dull itself
    s.surface.roughness = max(s.surface.roughness, 0.6 * path.soft);
    Skin k = skin_of(s);
    bool clear_screen = (s.is_lamp & CLEAR_SCREEN) != 0;
    uint dim = clear_screen ? 0 : (s.is_lamp >> DIM_AT);
    if (dim != 0)
    {
        path.carry *= 1.0 - float(dim) / 255.0;
        path.shine *= 1.0 - float(dim) / 255.0;
    }
    float3 sum = ((s.is_lamp & 1) != 0 ? path.shine : path.carry) * k.glow;
    if (frame.bounce == 0 && st.rim.screen_width > 0.0 && st.rim.strength > 0.0 && st.rim.screen_light <= 0.0)
        sum += path.carry * screenRim(st.rim, h, pixel, hits, s.is_lamp);
    if (ends_baked(h, path.soft))
    {
        PieceRest r = restOf(h.row);
        uint cell = cell_at(h.row, r.anchor_place + rotate(r.anchor_turn, h.pattern_point), r.full_size);
        float3 c = baked[cell];
        if (frame.dawn > 0.0) c = lerp(c, baked[cell + frame.baked], frame.dawn);
        shine_on(at, no_dot(sum + path.carry * c * (k.colour + k.mirror), st.sampling.dots, scattered));
        return;
    }

    if (frame.bounce == 0 || path.soft < 0.3)
        for (uint i = 0; i < 2; i++) sum += path.carry * edge_light(far_lights[i], h, k, view, frame.pixel * (ray.travelled + h.distance));

    bool water = (s.is_lamp & RUNS) != 0 && min(st.key.glint, st.rim.glint) < 1.0;
    // how much light arrives at what the camera sees: 1 as much as the strongest lamp gives, 0 deep shadow
    float arrives = 0.0;
    float rim_arrives = 0.0;
    uint far_places[2] = { frame.place_key, frame.place_rim };
    for (uint i = 0; i < 2; i++)
    {
        if (far_places[i] == NONE || far_lights[i].strength <= 0.0) continue;
        Ray a = asked[first + far_places[i]];
#if !FILM_LIGHT
        // a light behind the surface gives nothing here; a film decides that itself
        if (a.farthest <= 0.0) continue;
#endif
        float mine = 1.0 / solid(cone_of(far_lights[i])), other = frame.bounce < frame.bounces ? chance_of(k, a.way, view) : 0.0;
        float share = mine * mine / (mine * mine + other * other);
        float lit = a.farthest > 0.0 ? float(free[first + far_places[i]]) : 0.0;
        float far_b = brightness(far_light(far_lights[i], h.place));
        arrives += lit * saturate(dot(k.normal, a.way)) * far_b;
        if (i == 0) rim_arrives += lit * far_b * lerp(0.55, 1.0, saturate(dot(h.normal, a.way)));
        float3 colour = far_light(far_lights[i], h.place), line = drawn(far_lights[i], k, view, a.way, colour, colour);
        float3 all = leaves(h, s, k, view, lit, a.way, i, colour);
#if !FILM_LIGHT
        float shows = mirror_shows(far_lights[i], water ? min(k.roughness, SMOOTH) : k.roughness);
        if (shows < 1.0 && lit > 0.0)
        {
            Skin only = k;
            only.colour = float3(0.0);
            all = max(all - surface_light(only, a.way, view) * colour * (1.0 - shows), 0.0);
        }
#endif
        sum += path.carry * (share * all + lit * line);
    }
    float rough_share = smoothstep(0.30, 0.42, k.roughness);
    bool no_glow = all(k.glow == 0.0);
    if (frame.place_spot != NONE)
    {
        Ray a = asked[first + frame.place_spot];
        float weight;
        uint which = spot_of(spots, even_here(pixel, PAIR_FATE).y, weight);
        float lit = a.farthest > 0.0 ? float(free[first + frame.place_spot]) : 0.0;
        if (which != NONE)
        {
            float spot_b = weight * brightness(spot_light(spots[which], h.place));
            arrives += lit * saturate(dot(k.normal, a.way)) * spot_b;
            rim_arrives += lit * spot_b * lerp(0.55, 1.0, saturate(dot(h.normal, a.way)));
        }
        if (which != NONE && (FILM_LIGHT || lit > 0.0))
        {
            float3 colour = spot_light(spots[which], h.place) * weight;
            float3 all = leaves(h, s, k, view, lit, a.way, 2 + which, colour);
#if !FILM_LIGHT
            if (frame.bounce == 0 && frame.softens != 0 && lit > 0.0 && k.roughness > 0.3)
            {
                Skin only = k;
                only.colour = float3(0.0);
                float3 spec = min(surface_light(only, a.way, view) * colour, max(all, 0.0));
                float3 diff = max(all - spec, 0.0);
                spec = clamp_bright(spec, max(st.sampling.dots, 2.0 * frame.strongest));
                diff = clamp_bright(diff, max(st.sampling.dots * 2.0, 4.0 * frame.strongest));
                all = diff + spec;
                if (frame.softens != 0 && no_glow && rough_share > 0.0)
                    bounced[at] += path.carry * spec * rough_share;
            }
#endif
            sum += path.carry * all;
        }
    }
    if (frame.place_lamp != NONE && picks[at].lamp != NONE)
    {
        Lamp l = lamps[picks[at].lamp];
        Ray a = asked[first + frame.place_lamp];
        float lit = float(free[first + frame.place_lamp]);
        float3 colour = l.power * (picks[at].weight / l.area);
        float lamp_b = brightness(colour);
        arrives += lit * saturate(dot(k.normal, a.way)) * lamp_b;
        rim_arrives += lit * lamp_b * lerp(0.55, 1.0, saturate(dot(h.normal, a.way)));
        float3 all = leaves(h, s, k, view, lit, a.way, l.index, colour);
#if !FILM_LIGHT
        if (any(l.across != 0.0) && lit > 0.0)
        {
            Skin only = k;
            only.colour = float3(0.0);
            all -= surface_light(only, a.way, view) * colour * (1.0 - from_here(k.roughness));
        }
        if (frame.bounce == 0 && frame.softens != 0 && lit > 0.0 && k.roughness > 0.3)
        {
            float3 pos = max(all, 0.0);
            Skin only = k;
            only.colour = float3(0.0);
            float3 spec_raw = surface_light(only, a.way, view) * colour;
            if (any(l.across != 0.0)) spec_raw *= from_here(k.roughness);
            float3 spec = min(spec_raw, pos);
            float3 diff = max(pos - spec, 0.0);
            spec = clamp_bright(spec, max(st.sampling.dots, 2.0 * frame.strongest));
            diff = clamp_bright(diff, max(st.sampling.dots * 2.0, 4.0 * frame.strongest));
            all = diff + spec;
            if (frame.softens != 0 && no_glow && rough_share > 0.0)
                bounced[at] += path.carry * spec * rough_share;
        }
#endif
        sum += path.carry * max(all, 0.0);
    }
    if (frame.bounce == 0 && st.rim.screen_width > 0.0 && st.rim.strength > 0.0 && st.rim.screen_light > 0.0)
    {
        float rim_scale = screenRimScale(st.rim, rim_arrives, screenRimRef(st, spots, lamps));
        if (rim_scale > 0.0)
            sum += path.carry * screenRim(st.rim, h, pixel, hits, s.is_lamp) * rim_scale;
    }
    shine_on(at, no_dot(sum, st.sampling.dots, scattered));
    if (frame.bounce == 0) share[at] = saturate(arrives / frame.strongest);
    if (frame.softens != 0 && frame.bounce == 0 && k.roughness > 0.3 && no_glow)
    {
        float fres = pow(1.0 - saturate(dot(k.normal, view)), 5.0);
        float3 spec_tint = lerp(k.mirror, float3(1.0), fres) * (0.5 * rough_share);
        dull[at] = float4(k.colour + spec_tint + 0.002, 0.0);
    }
    // On a dry path water stands still at `kept_time`: what a stone mirrors of it is kept too. Only water that the
    // camera sees runs, and all that is seen in it.
    if (frame.bounce == 0 && (s.is_lamp & (RUNS | CLEAR_SCREEN)) != 0)
    {
        running = true;
        paths[at].soft = running_soft(path.soft);
    }
    // what a memory may keep has no such light here, with or without one
    if (frame.calms != 0 && frame.bounce == 0 && (running || (frame.splits == 0 && k.roughness < 0.3)))
        front[at] = float4(light[at], max(k.roughness, 0.001));
    if (frame.bounce >= frame.bounces) return;

    float2 fate = even_here(pixel, PAIR_FATE);
    float refl_scale = 1.0;
    if (clear_screen)
    {
        float transmit = float((s.is_lamp >> DIM_AT) & 0xffu) / 255.0;
        float fres = mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness).x;
        float t_w = transmit * (1.0 - fres);
        float p_trans = t_w > 1e-5 ? clamp(t_w / max(t_w + fres, 1e-5), 0.0, 0.95) : 0.0;
        if (fate.x < p_trans)
        {
            float exit_dist = 0.002;
            if (h.row != NO_PIECE)
            {
                PieceRest r = restOf(h.row);
                float3 local_o = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
                float3 local_d = rotate(r.anchor_turn, rotateBack(h.turn, ray.way));
                float3 half_sz = 0.5 * r.full_size;
                float3 inv_d = 1.0 / select(abs(local_d) < 1e-6, float3(1e-6), local_d);
                float3 t1 = (-half_sz - local_o) * inv_d;
                float3 t2 = (half_sz - local_o) * inv_d;
                float3 tfar = max(t1, t2);
                float t_exit = min(tfar.x, min(tfar.y, tfar.z));
                exit_dist = max(t_exit, 0.0) + max(0.003, 2e-5 * h.distance);
            }
            float3 carried = path.carry * (t_w / p_trans);
            Path next = { carried, 0.0, carried, running_soft(path.soft) };
#if FINAL_RULES_TWO
            next.last = path_pdf(0.0, scattered);
#endif
            paths[at] = next;
            float travelled = ray.travelled + h.distance + exit_dist;
            rays[at] = { h.place + ray.way * exit_dist, FARTHEST, ray.way, travelled };
            return;
        }
        fate.x = (fate.x - p_trans) / max(1.0 - p_trans, 1e-5);
        refl_scale = 1.0 / max(1.0 - p_trans, 1e-5);
    }
    bool diffuse;
    float3 way = chosen_way(k, view, fate.x, even_here(pixel, PAIR_NEXT), diffuse);
    float chance = chance_of(k, way, view);
    if (chance <= 0.0) return;
    float3 whole = surface_light(k, way, view), all = whole / (PI * chance) * refl_scale;
    Skin only = k;
    only.colour = float3(0.0);
    float soft = water ? min(k.roughness, SMOOTH) : k.roughness;
    float3 thrown = surface_light(only, way, view), shine = thrown * ((1.0 - from_here(soft)) / (PI * chance) * refl_scale);
    if (frame.softens != 0 && frame.bounce == 0 && k.roughness > 0.3 && no_glow)
    {
        float diff_w = saturate(1.0 - brightness(thrown) / max(brightness(whole), 1e-9));
        dull[at].w = lerp(diff_w, 1.0, rough_share);
    }
    Path next = { path.carry * all, chance, path.carry * shine, max(path.soft, soft) };
#if FINAL_RULES_TWO
    bool diffuse_hop = diffuse && any(k.colour > 0.0);
    next.last = path_pdf(chance, scattered || diffuse_hop || k.roughness >= A_MIRROR);
#endif
    // a ripple can throw light below the level of the water; it comes up again
    float under = dot(way, h.normal);
    if (under <= 0.0) way = normalize(way + h.normal * (0.002 - 2.0 * under));
    // on a nearly black surface most paths end here; the others count for more, so the mean stays right
    if (k.roughness > 0.3)
    {
        float max_c = max(next.carry.r, max(next.carry.g, next.carry.b));
        if (frame.softens != 0 && max_c <= 1e-6) return;
        float stay = saturate(8.0 * max_c);
        if (frame.softens != 0 && frame.bounce == 0) stay = max(stay, 0.25);
        if (even_here(pixel, PAIR_END).x >= stay) return;
        next.carry /= stay;
        next.shine /= stay;
    }
    if (running) next.soft = running_soft(next.soft);
    paths[at] = next;
    float travelled = ray.travelled + h.distance;
    // only a mirror shows what light does not notice, and only on paths of which nothing is kept; the sign tells it
    bool mirror = running && (k.roughness < A_MIRROR || (frame.bounce == 0 && h.row == NO_PIECE));
    if (frame.unlit != 0 && !mirror) travelled = -travelled;
    rays[at] = { off_surface(h, ray.travelled, way), FARTHEST, way, travelled };
}
