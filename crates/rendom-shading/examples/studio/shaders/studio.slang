// The photo studio of the examples and tests: blocks and spheres under one key light and one rim light, drawn by
// following paths of light. It is no renderer for films; it only shows the functions of this crate.
#include "studio_params.slang"
#include "rendom/shading/block.slang"
#include "rendom/shading/water.slang"
#include "rendom/shading/glow.slang"
#include "rendom/shading/metal.slang"

// The same fields as `Object` in studio/mod.rs.
struct Object
{
    float3 centre; uint shape;            // 0 block, 1 sphere, 2 level water, 3 level ground
    float3 size_half; uint material;      // 0 slate, 1 honey, 2 rock, 3 water, 4 pane, 5 metal
    float3 anchor; uint seed;
    float3 x, y, z;                       // the axes of the piece in the world
};
struct Frame
{
    float3 eye; float spread;             // size of a pixel at one metre
    float3 right; float time;
    float3 up; uint first_sample;
    float3 forward; uint samples;
    uint2 size; uint objects; uint bounces;
    uint white;                           // 1: even white light, and nothing takes light away
    uint pattern;                         // 0 right; mistakes on purpose for the tests: 1 world space, 2 divided by the size
    uint fade;                            // 0: relief finer than a pixel is drawn all the same
    float stage;                          // the pools of light are larger by this factor
    uint plain;                           // 1: plain boxes, relief only in the light
};
ConstantBuffer<Frame> frame;
StructuredBuffer<Look> look;
StructuredBuffer<StudioSet> studio;
StructuredBuffer<Object> objects;
RWTexture2D<float4> sum;

// ---- chance numbers: one evenly filled row for each question asked, shifted for each pixel
struct Dice
{
    uint pixel, sample, asked;
    [mutating] float next()
    {
        static const uint STEP[16] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
                                       0xCBBB9D5Du, 0x629A292Au, 0x9159015Au, 0x152FECD8u, 0x67332667u, 0x8EB44A87u, 0xDB0C2E0Du, 0x47B5481Du };
        uint d = asked++;
        return d < 16 ? unit(hash(pixel, d) + sample * STEP[d]) : unit(hash(hash(pixel, d), sample));
    }
};

void frame_of(float3 n, out float3 a, out float3 b)
{
    a = normalize(abs(n.z) < 0.9 ? cross(float3(0, 0, 1), n) : cross(float3(1, 0, 0), n));
    b = cross(n, a);
}

// ---- lights
struct Lamp { float3 way; float cone; float3 light; };       // cone: cosine of half the width; light: on a face turned to it
Lamp lamp(uint i)
{
    StudioLight l = i == 0 ? studio[0].key : studio[0].rim;
    float a = radians(l.azimuth), e = radians(l.elevation);
    Lamp o = { float3(cos(e) * sin(a), -cos(e) * cos(a), sin(e)), cos(radians(0.5 * l.size)), l.colour * l.strength };
    return o;
}
float solid(float cone) { return TURN * (1.0 - cone); }
// The light is a round pool in the middle of the stage.
float pool(uint i, float3 p, float3 way)
{
    StudioLight l = i == 0 ? studio[0].key : studio[0].rim;
    float3 q = p - float3(0, 0, 0.3);
    return 1.0 - smoothstep(0.45, 1.0, length(q - way * dot(q, way)) / (l.pool * frame.stage));
}
float3 sky(float3 d)
{
    StudioSky s = studio[0].sky;
    return lerp(s.low, s.high, pow(saturate(d.z), 0.5)) * smoothstep(-0.02, 0.05, d.z);
}

// ---- shapes
// In the engine both come with the hit: a chance place in the endless stone for each piece, and the point in metres.
float3 piece_offset(uint seed) { return 40.0 * unit3(hash(seed, 0xA11CEu)) - 20.0; }
Stone stone_of(uint material) { return material == 0 ? look[0].slate : material == 1 ? look[0].honey : look[0].rock; }
bool is_stone(Object o) { return o.material < 3; }

float3 point_of(Object o, float3 p)
{
    float3 at = p - o.anchor + piece_offset(o.seed);
    if (frame.pattern == 1) at = o.centre + p.x * o.x + p.y * o.y + p.z * o.z;
    if (frame.pattern == 2) at = (p - o.anchor) / (2.0 * o.size_half) * 0.4 + piece_offset(o.seed);
    return at;
}

// Every ray must see the same surface, or a ray that starts on it finds itself inside.
static const int SETS = 4;
float shape_distance(Object o, Stone s, float3 p, float pixel)
{
    float3 at = point_of(o, p);
    if (o.shape == 0) return block_distance(p, 2.0 * o.size_half, at, pixel, o.seed, s, SETS);
    float d = length(p) - o.size_half.x, reach = stone_reach(s), split;
    return d > 2.0 * reach ? d - reach : d - stone_relief(at, pixel, o.seed, s, SETS, split).height;
}

struct Hit { float t; uint object; float3 p; };

// Is there anything on the way? `path`: metres from the eye to `from`, for the size of a pixel.
bool find(float3 from, float3 dir, float path, float limit, bool any, out Hit hit)
{
    hit.t = limit; hit.object = 0xFFFFFFFFu; hit.p = float3(0.0);
    for (uint i = 0; i < frame.objects; i++)
    {
        Object o = objects[i];
        float3 q = from - o.centre;
        if (o.shape >= 2)
        {
            float t = -q.z / dir.z;
            if (dir.z < 0.0 && t > 1e-4 && t < hit.t) { hit.t = t; hit.object = i; hit.p = q + dir * t; if (any) return true; }
            continue;
        }
        float3 a = float3(dot(q, o.x), dot(q, o.y), dot(q, o.z)), d = float3(dot(dir, o.x), dot(dir, o.y), dot(dir, o.z));
        bool carved = is_stone(o) && frame.plain == 0;
        Stone s = stone_of(o.material);
        float grow = carved ? stone_reach(s) : 0.0, near, far;
        if (o.shape == 0)
        {
            float3 inv = 1.0 / select(abs(d) < 1e-9, float3(1e-9), d);
            float3 u = (-o.size_half - grow - a) * inv, v = (o.size_half + grow - a) * inv;
            float3 lo = min(u, v), hi = max(u, v);
            near = max(lo.x, max(lo.y, lo.z)); far = min(hi.x, min(hi.y, hi.z));
        }
        else
        {
            float r = o.size_half.x + grow, b = dot(a, d);
            float3 side = a - d * b;
            float root = r * r - dot(side, side);
            if (root < 0.0) continue;
            root = sqrt(root);
            near = -b - root; far = -b + root;
        }
        if (far < max(near, 1e-4) || near > hit.t) continue;
        if (!carved)
        {
            if (near > 1e-4) { hit.t = near; hit.object = i; hit.p = a + d * near; if (any) return true; }
            continue;
        }
        float t = max(near, 0.0), step = 0.0, skin = near <= 0.0 && path > 0.0 ? 1.5 * grow : -1.0;
        for (uint k = 0; k < 160 && t < min(far, hit.t); k++)
        {
            float3 p = a + d * t;
            float pixel = (path + t) * frame.spread;
            float gap = shape_distance(o, s, p, frame.fade == 0 ? 0.0 : pixel);
            // a ray may begin a little inside the rough skin it comes from: let it out first
            if (gap < 0.0 && t <= skin) { step = max(-0.7 * gap, 0.0002); t += step; continue; }
            if (gap < 0.0)
            {
                // a steep ledge was stepped over: go back to its face
                skin = -1.0;
                float before = t - step;
                for (uint j = 0; j < 6; j++)
                {
                    float middle = 0.5 * (before + t);
                    if (shape_distance(o, s, a + d * middle, frame.fade == 0 ? 0.0 : pixel) < 0.0) t = middle; else before = middle;
                }
                p = a + d * t;
                gap = 0.0;
            }
            if (gap < max(0.00015, 0.2 * pixel)) { hit.t = t; hit.object = i; hit.p = p; if (any) return true; break; }
            skin = -1.0;
            step = max(0.7 * gap, 0.0001);
            t += step;
        }
    }
    return hit.object != 0xFFFFFFFFu;
}

// ---- what the surface is like at a hit; the normal comes back in the world
Skin surface_at(Hit h, float3 to_eye, float path, out float3 plain)
{
    Object o = objects[h.object];
    float3 at = point_of(o, h.p);
    float3 eye = float3(dot(to_eye, o.x), dot(to_eye, o.y), dot(to_eye, o.z)), up = float3(o.x.z, o.y.z, o.z.z);
    float pixel = path * frame.spread, edge = 1e9;
    float3 n = float3(0, 0, 1);
    if (o.shape == 1) n = normalize(h.p);
    if (o.shape == 0)
    {
        n = block_normal(h.p, 2.0 * o.size_half, at, pixel, o.seed, stone_of(is_stone(o) ? o.material : 1));
        if (!is_stone(o)) { float3 q = abs(h.p) / o.size_half; n = sign(h.p) * float3(q.x > max(q.y, q.z), q.y >= max(q.x, q.z), q.z >= max(q.x, q.y)); n = normalize(n); }
        edge = block_edge(h.p, 2.0 * o.size_half);
    }
    pixel = pixel_size(path, frame.spread, dot(n, eye));
    if (frame.fade == 0) pixel = 0.0;
    Skin s;
    switch (o.material)
    {
        case 3:
            s = water(o.shape == 2 ? h.p.xy : at.xy, frame.time, pixel, o.seed, look[0].water);
            // on a ball the ripples lie along the skin
            if (o.shape != 2) { float3 a, b; frame_of(n, a, b); s.normal = normalize(a * s.normal.x + b * s.normal.y + n * s.normal.z); }
            break;
        case 4: s = pane(at, h.p, n, pixel, o.seed, look[0].pane); break;
        case 5: s = metal(at, n, pixel, o.seed, look[0].metal); break;
        default: s = stone(at, n, up, edge, pixel, o.seed, stone_of(o.material)); break;
    }
    s.normal = s.normal.x * o.x + s.normal.y * o.y + s.normal.z * o.z;
    s.normal = face_eye(s.normal, to_eye);
    plain = n.x * o.x + n.y * o.y + n.z * o.z;
    if (frame.white != 0)
    {
        s.glow = float3(0.0);
        if (o.material == 5) s.mirror = float3(1.0); else s.colour = float3(1.0);
    }
    return s;
}

// ---- a chance direction, more often where the surface sends more light, and how often it is taken
float mirror_part(Skin s, float nv)
{
    float3 m = mirrored(s.mirror, nv, s.roughness);
    float a = max(m.r, max(m.g, m.b)), b = max(s.colour.r, max(s.colour.g, s.colour.b)) * (1.0 - a);
    return clamp(a / max(a + b, 1e-6), 0.15, 0.95);
}
float taken(Skin s, float3 l, float3 v)
{
    float nl = dot(s.normal, l), nv = max(dot(s.normal, v), 0.012);
    if (nl <= 0.0) return 0.0;
    float a = s.roughness * s.roughness, a2 = a * a;
    float3 h = normalize(l + v), x = cross(s.normal, h);
    float nh = saturate(dot(s.normal, h)), d = dot(x, x) + a2 * nh * nh;
    // facets seen from the eye: 1 / (4 nv) of the half vector's share, Smith for the eye alone
    float facets = a2 / (0.5 * TURN * d * d) / (2.0 * (nv + sqrt(a2 + (1.0 - a2) * nv * nv)));
    return lerp(nl * (2.0 / TURN), facets, mirror_part(s, nv));
}
float3 choose(Skin s, float3 v, inout Dice dice)
{
    float3 a, b;
    frame_of(s.normal, a, b);
    float pick = dice.next(), u = dice.next() * TURN, w = dice.next();
    float nv = max(dot(s.normal, v), 0.012);
    if (pick >= mirror_part(s, nv))
    {
        float r = sqrt(w);
        return normalize(a * (r * cos(u)) + b * (r * sin(u)) + s.normal * sqrt(max(0.0, 1.0 - w)));
    }
    // facets as the eye sees them: a cap of the sphere in stretched space (Dupuy and Benyoub 2023)
    float k = s.roughness * s.roughness;
    float3 e = normalize(float3(dot(v, a) * k, dot(v, b) * k, nv));
    float z = (1.0 - w) * (1.0 + e.z) - e.z, r = sqrt(saturate(1.0 - z * z));
    float3 h = float3(r * cos(u), r * sin(u), z) + e;
    h = normalize(float3(h.xy * k, max(h.z, 1e-6)));
    float3 m = a * h.x + b * h.y + s.normal * h.z;
    return reflect(-v, m);
}

float3 path_light(float3 from, float3 dir, inout Dice dice)
{
    float3 light = float3(0.0), carry = float3(1.0);
    float path = 0.0, soft = 0.0, last = 0.0;            // last: how often the last direction was taken; 0 for the eye
    for (uint bounce = 0; bounce <= frame.bounces; bounce++)
    {
        Hit h;
        if (!find(from, dir, path, 1e6, false, h))
        {
            if (bounce > 0) for (uint i = 0; i < 2; i++)
            {
                Lamp l = lamp(i);
                if (dot(dir, l.way) > l.cone)
                {
                    float other = 1.0 / solid(l.cone);
                    light += carry * l.light * pool(i, from, l.way) * (0.5 * TURN * other) * (last * last / (last * last + other * other));
                }
            }
            return light + carry * sky(dir);
        }
        path += h.t;
        float3 plain, v = -dir;
        Skin s = surface_at(h, v, bounce == 0 ? path : path * 4.0, plain);
        // what is seen only in a dull surface may be dull itself: no sparks from light that went through a mirror
        s.roughness = max(s.roughness, 0.6 * soft);
        if (objects[h.object].material == 3) carry *= 1.0 - look[0].water.dark;
        light += carry * s.glow;
        float3 at = from + dir * h.t + plain * max(0.0004, 0.6 * path * frame.spread);
        if (frame.white == 0) for (uint i = 0; i < 2; i++)
        {
            Lamp l = lamp(i);
            float c = 1.0 - dice.next() * (1.0 - l.cone), u = dice.next() * TURN, r = sqrt(max(0.0, 1.0 - c * c));
            float3 a, b;
            frame_of(l.way, a, b);
            float3 way = normalize(l.way * c + a * (r * cos(u)) + b * (r * sin(u)));
            float3 back = surface_light(s, way, v);
            float there = pool(i, at, l.way);
            Hit dark;
            if (there * max(back.r, max(back.g, back.b)) <= 0.0 || find(at, way, path, 1e6, true, dark)) continue;
            float mine = 1.0 / solid(l.cone), other = taken(s, way, v);
            light += carry * back * l.light * there * (mine * mine / (mine * mine + other * other));
        }
        float3 next = choose(s, v, dice);
        last = taken(s, next, v);
        if (last <= 0.0) return light;
        carry *= surface_light(s, next, v) / (0.5 * TURN * last);
        if (frame.white != 0) return carry;      // light 1 from everywhere, from other white things as well
        // on a dull dark surface most paths end here; the others count for more, so the mean stays right
        if (s.roughness > 0.3)
        {
            float stay = saturate(2.5 * max(carry.r, max(carry.g, carry.b)));
            if (dice.next() >= stay) return light;
            carry /= stay;
        }
        from = at;
        soft = max(soft, s.roughness);
        dir = next;
    }
    return light;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    float4 total = frame.first_sample == 0 ? float4(0.0) : sum[id.xy];
    for (uint i = 0; i < frame.samples; i++)
    {
        Dice dice = { hash(id.x, id.y), frame.first_sample + i, 0 };
        float2 j = float2(dice.next() + dice.next(), dice.next() + dice.next()) * 0.75 - 0.75 + 0.5;
        float2 uv = (float2(id.xy) + j - 0.5 * float2(frame.size)) * frame.spread;
        float3 light = path_light(frame.eye, normalize(frame.forward + frame.right * uv.x - frame.up * uv.y), dice);
        total += float4(light, 1.0);
    }
    sum[id.xy] = total;
}
