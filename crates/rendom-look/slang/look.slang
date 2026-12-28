// What all passes of this crate share. The records are written in src/passes.rs in the same order.
#ifndef RENDOM_LOOK
#define RENDOM_LOOK
import film;
import hit;
import piece;
import random;
#include "rendom/shading/stone.slang"
#include "rendom/shading/block.slang"
#include "rendom/shading/water.slang"
#include "rendom/shading/glow.slang"
#include "rendom/shading/metal.slang"
#include "look_params.slang"

static const uint NONE = 0xffffffffu;
static const float PI = 3.14159265;
static const float FARTHEST = 100000.0;

struct LookFrame
{
    float3 eye;       float lens;         // radius of the opening
    float3 right;     float focus;        // right, middle and up come from Camera::frame
    float3 middle;    float pixel;        // size of a pixel one metre away
    float3 up;        uint sample;
    uint2 size;       uint2 seed;
    FilmMoment moment;
    float time;                           // seconds
    uint bounce;                          // 0 for the rays of the camera
    uint bounces;                         // how many reflections follow at most
    uint objects;                         // length of the list `named`
    uint lamps;
    uint spots;
    uint places;                          // shadow rays for each pixel
    uint place_key;                       // which of them; NONE: not asked
    uint place_rim;
    uint place_lamp;
    uint place_spot;
    uint place_beam;
    float strongest;                      // what the brightest lamp shows on a white matte face
    uint kept_frame;                     // frame and time for all that may be kept: the same in every frame while
    float kept_time;                      // the camera stands still, otherwise those of this frame
    int kept_tick;
    uint memory;                          // MEMORY_OFF, MEMORY_STORE or MEMORY_READ
    uint clusters;                        // of lamps
    uint baked;                           // how many cells a bake has, see bake.slang; 0: there is none
    float dawn;                           // how far the light has gone from the first bake to the second
    uint keeps_water;                     // 0: a light of the film may shine where no lamp does
    uint splits;                          // 1: the fog before the first thing stays apart until the pass `join`
    uint unlit;                           // 1: there are things that light does not notice
    uint covers;                          // 1: the buffer `bare` tells where such a thing stands before what is kept
    uint tile_x;                          // tiles of the plan of samples, see slots.slang; 0: each place is its own pixel
    uint tile_y;
    uint softens;                         // 1: the light that soften.slang may smooth is also summed by itself
    uint calms;                           // 1: the same for the light that calm.slang may spread
    uint place_shaft;                     // shadow ray from a point in the fog to a light far away
    uint shapes;                          // 1: some pieces are no boxes, see edges.slang
    uint shafts;                          // 1: what is missing in the fog is summed by itself, see shade.slang
    uint half_air;                        // 1: evaluate fog and shafts at half resolution with bilateral upsampling
};
ConstantBuffer<LookFrame> frame;

// ---------------------------------------------------------------- what is kept from frame to frame
// A path is DRY as long as it has met nothing that runs with the time, such as water. Its light, without the fog before
// the first thing, is a function of what stands in the key of the memory (rendom-render/src/memory.rs) and of nothing
// else: it takes `kept_frame` and `kept_time`. A path that is not dry takes the frame's own. The fog before the first
// thing is never kept.
static const uint MEMORY_OFF = 0, MEMORY_STORE = 1, MEMORY_READ = 2;

// One sample of one pixel. A dry path keeps its light. Water keeps what of it stands still: where the ray meets it, and
// which lamps reach it; its ripples, and all that is seen in them, are asked anew.
struct Remembered
{
    uint far;         // bits of a float: way to the first thing, SKY where there is none; its sign: the beam's point lies in shadow
    uint3 light;      // dry: bits of the light that comes from there, before the fog; water: IS_WATER, object, lamps
};
static const uint NOT_KEPT = 0xffffffffu;  // in `far`: nothing is known of this sample
static const uint IS_WATER = 0xffffffffu;  // no light has these bits
static const uint LIT_KEY = 1, LIT_RIM = 2, LIT_SPOT = 4, LIT_LAMP = 8, LIT_SHAFT = 16;
static const float SKY = 1e30;
bool is_kept(Remembered r) { return r.far != NOT_KEPT; }
// Does the fog's point see its light? Light that is kept has the answer in the last bit of its red.
bool shaft_free(Remembered r) { return r.light.x == IS_WATER ? (r.light.z & LIT_SHAFT) != 0 : (r.light.x & 1) != 0; }
bool is_water(Remembered r) { return is_kept(r) && r.light.x == IS_WATER; }
bool is_dry(Remembered r) { return is_kept(r) && r.light.x != IS_WATER; }
// Water that can be kept: a level plane, not a piece.
bool is_level(Hit h) { return h.distance > 0.0 && h.row == NO_PIECE && all(h.normal == float3(0, 0, 1)); }

// Does this path run with the time? Set it before the first random number.
static bool running = false;
uint noise_frame() { return running ? frame.moment.frame : frame.kept_frame; }
float time_here() { return running ? frame.time : frame.kept_time; }
FilmMoment moment_here()
{
    FilmMoment m = frame.moment;
    if (!running) { m.tick = frame.kept_tick; m.frame = frame.kept_frame; }
    return m;
}

// Which look an object has. Sorted by object.
// parts: 0, or the first of its parts in `part_named`, counted from 1. A part without a look of its own has its object's.
struct Named { uint object; uint family; uint slot; float snow; uint unlit; uint parts; };
#ifndef MESHES
#define MESHES 0
#endif
static const uint PLAIN = 0, STONE = 1, WATER = 2, PANE = 3, METAL = 4;       // from 5 on: looks of the film

// A surface between the passes.
struct Shown
{
    Surface surface;
    uint is_lamp;     // bit 0: its glow is also one of the lamps; bit 1: it runs with the time
};
// What a scene has at all is known when its shaders are made, so the others do not ask for each pixel.
#ifndef SHAFTS
#define SHAFTS 1
#endif
#ifndef SHAPES
#define SHAPES 1
#endif
static const uint RUNS = 2, FAST_WATER = 4, DIM_AT = 8;    // from this bit on, 8 bits: how much less it mirrors than it should
// Smoother than this a surface is a mirror, and shows what light does not notice. Its light is not kept where there is
// such a thing, because the memory knows nothing of it.
static const float A_MIRROR = 0.15;

// What a light path has gone through so far.
struct Path
{
    float3 carry;     // share of the light that still arrives at the eye
    float last;       // how often the last direction was chosen; 0 for the camera
    float3 shine;     // the same share for glowing panes, whose light on dull faces is already counted
    float soft;       // roughest surface on the way; its sign: the path runs with the time
};
bool runs(float soft) { return (asuint(soft) >> 31) != 0; }
float running_soft(float soft) { return asfloat(asuint(soft) | 0x80000000u); }

// A small light: a pane or a ball.
struct Lamp
{
    float3 place;     uint index;
    float3 across;    float radius;       // half the pane along its two sides; 0 for a ball
    float3 along;     float thick;        // half pane thickness, or Fast shadow radius for a carried ball
    float3 power;     float area;         // colour * brightness * area
};

// The thickness of a lamp that shines to one side only, that of `across` x `along`. What lies behind it is in its shadow, for
// the lamp lies on the front of a body; only the glow in the fog, which asks for no shadow, has to know.
static const float ONE_SIDE = -1e-4;

// What every point asks of every lamp, and nothing more: with a hundred windows this is read most of all.
struct Brief
{
    float3 place;     float radius;
    float3 normal;    float bright;       // normal 0 for a ball
};

// Lamps that lie side by side, such as the panes of one window: from far away they count as one.
struct Cluster
{
    float3 middle;    float reach;        // a ball around all of them
    float bright;     uint first; uint count; uint unused;
};

struct Pick { uint lamp; float weight; }; // the lamp chosen for a pixel, and its mean brightness times this is its light

uint index_of(uint2 pixel) { return pixel.y * frame.size.x + pixel.x; }
float brightness(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// Half-res air: one deterministic anchor pixel per 2x2 quad per sample (independent of frame order and memory mode).
uint2 air_half_size() { return (frame.size + 1u) / 2u; }
uint2 air_anchor_offset(uint2 hxy, uint sample_idx)
{
    uint pick = (sample_idx + ((hxy.x & 1u) << 1) + (hxy.y & 1u)) & 3u;
    return uint2(pick & 1u, (pick >> 1) & 1u);
}
uint2 air_anchor_slot(uint2 hxy, uint sample_idx)
{
    return min(hxy * 2u + air_anchor_offset(hxy, sample_idx), frame.size - 1u);
}
bool is_air_anchor(uint2 slot_xy, uint sample_idx)
{
    return all(slot_xy == air_anchor_slot(slot_xy / 2u, sample_idx));
}

// ---------------------------------------------------------------- random numbers
// The one list of dimensions. Each name stands for a pair of numbers.
static const uint PAIR_PIXEL = 0, PAIR_LENS = 2;                    // fixed by random.slang
static const uint PAIR_KEY = 0, PAIR_RIM = 2, PAIR_LAMP = 4,        // from RANDOM_LOOK on, 18 for each reflection
                  PAIR_SPOT = 6, PAIR_BEAM = 8, PAIR_CHOICE = 10,   // choice: lamp, step in the fog
                  PAIR_NEXT = 12, PAIR_FATE = 14, PAIR_END = 16;    // fate: lobe, spot; end: whether the path goes on
static const uint PAIRS_OF_BOUNCE = 18;

// Mixes the bits of a number so that every bit depends on the lower ones only: a shuffle of the binary tree.
// Laine and Karras (2011) as used by Burley, "Practical Hash-based Owen Scrambling" (2020); written from the paper.
uint stir(uint x, uint seed)
{
    x = reversebits(x);
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return reversebits(x);
}

// Two numbers from 0 to 1, evenly spread over the samples of this pixel: the first 2, 4, 8 ... samples fill the square
// evenly for any count, and each pixel, frame and pair has an order of its own (Sobol's first two dimensions).
static uint planned_sample = 0;
float2 even(uint2 pixel, uint dimension)
{
    uint seed = randomOfSample(frame.seed, noise_frame(), pixel, 0, dimension);
    uint i = reversebits(stir(reversebits(frame.tile_x != 0 ? planned_sample : frame.sample), seed));
    uint x = reversebits(i), y = 0;
    for (uint v = 1u << 31, k = i; k != 0; k >>= 1, v ^= v >> 1) if ((k & 1) != 0) y ^= v;
    x = stir(x, mix_bits(seed + 1u));
    y = stir(y, mix_bits(seed + 2u));
    return float2(randomUnit(x), randomUnit(y));
}
float2 even_here(uint2 pixel, uint pair) { return even(pixel, RANDOM_LOOK + PAIRS_OF_BOUNCE * frame.bounce + pair); }

float2 on_disc(float2 u)
{
    float r = sqrt(u.x), a = TURN * u.y;
    return r * float2(cos(a), sin(a));
}
void frame_of(float3 n, out float3 a, out float3 b)
{
    a = normalize(abs(n.z) < 0.9 ? cross(float3(0, 0, 1), n) : cross(float3(1, 0, 0), n));
    b = cross(n, a);
}

// ---------------------------------------------------------------- lights far away and spots
float cone_of(Far l) { return cos(radians(0.5 * l.size)); }                  // cosine of half the width
float solid(float cone) { return TURN * max(1.0 - cone, 1e-7); }
float3 way_of(Far l) { return normalize(l.direction); }
// The light of a parallel lamp is a round pool around the place it aims at.
float pool_of(Far l, float3 p)
{
    float3 q = p - l.aim, way = way_of(l);
    return 1.0 - smoothstep(1.0 - l.pool_edge, 1.0, length(q - way * dot(q, way)) / l.pool);
}
float3 far_light(Far l, float3 p) { return l.strength > 0.0 ? l.colour * (l.strength * pool_of(l, p)) : float3(0.0); }
float3 far_way(Far l, float2 u)
{
    float3 a, b, way = way_of(l);
    frame_of(way, a, b);
    float c = 1.0 - u.x * (1.0 - cone_of(l)), r = sqrt(max(0.0, 1.0 - c * c)), t = TURN * u.y;
    return normalize(way * c + a * (r * cos(t)) + b * (r * sin(t)));
}

float3 spot_axis(Spot s) { return normalize(s.target - s.place); }
// What a white matte face at p that looks at the lamp shows.
float3 spot_light(Spot s, float3 p)
{
    float3 to = p - s.place;
    float d2 = max(dot(to, to), 1e-4), full = dot(s.target - s.place, s.target - s.place);
    float angle = acos(clamp(dot(to, spot_axis(s)) / sqrt(d2), -1.0, 1.0)), half_angle = radians(0.5 * s.angle);
    return s.colour * (s.strength * full / d2 * (1.0 - smoothstep(half_angle * (1.0 - s.edge), half_angle, angle)));
}
// The spot this pixel asks in this sample, and one over its chance.
uint spot_of(StructuredBuffer<Spot> spots, float u, out float weight)
{
    uint lit = 0;
    for (uint i = 0; i < frame.spots; i++) lit += spots[i].strength > 0.0 ? 1 : 0;
    weight = float(lit);
    uint which = min(uint(u * float(lit)), max(lit, 1) - 1);
    for (uint i = 0; i < frame.spots; i++)
        if (spots[i].strength > 0.0 && which-- == 0) return i;
    return NONE;
}

// ---------------------------------------------------------------- sky
float3 sky_glow(Sky s, float3 d)
{
    float angle = acos(clamp(dot(d, normalize(s.glow_way)), -1.0, 1.0)) / radians(s.glow_size);
    return s.glow * exp(-angle * angle);
}
float3 sky_light(Sky s, float3 d) { return lerp(s.low, s.high, pow(saturate(d.z), s.fall)) + sky_glow(s, d); }

// The glow around the moon, in the sky and in the fog alike.
float3 moon_glow(Moon m, float3 d)
{
    if (m.bright <= 0.0) return float3(0.0);
    float angle = degrees(acos(clamp(dot(d, normalize(m.way)), -1.0, 1.0))) / m.halo_size;
    // a bright core and a wide rest
    return m.colour * (m.bright * m.halo * (0.6 * exp(-5.0 * angle) + 0.4 * exp(-angle * angle)));
}
// The disc itself: grey plains, and a little darker towards its edge.
float3 moon_disc(Moon m, float3 d)
{
    float3 way = normalize(m.way), a, b;
    if (m.bright <= 0.0 || dot(d, way) <= 0.0) return float3(0.0);
    frame_of(way, a, b);
    float2 q = float2(dot(d, a), dot(d, b)) / (dot(d, way) * tan(radians(0.5 * m.size)));
    float r2 = dot(q, q);
    if (r2 >= 1.0) return float3(0.0);
    float3 ball = float3(q, sqrt(1.0 - r2));
    if (m.turn != 0.0)
    {
        float c = cos(radians(m.turn)), s = sin(radians(m.turn));
        ball = float3(c * ball.x + s * ball.z, ball.y, c * ball.z - s * ball.x);
    }
    float plains = smooth_noise(ball * 1.5 + 4.2, 921).height + 0.55 * smooth_noise(ball * 3.3 + 1.7, 922).height + 0.25 * smooth_noise(ball * 7.5, 923).height;
    float edge = m.soft > 0.0 ? 1.0 - smoothstep(1.0 - m.soft, 1.0, sqrt(r2)) : 1.0;
    float grey = 1.0 - 0.75 * m.marks * smoothstep(-0.05, 0.38, plains) - 0.12 * m.marks * smoothstep(0.1, 0.5, smooth_noise(ball * 11.0, 924).height);
    return m.colour * (m.bright * grey * edge * lerp(0.72, 1.0, sqrt(1.0 - r2)));
}

// ---------------------------------------------------------------- surfaces
Skin skin_of(Shown s)
{
    Skin k;
    k.normal = s.surface.normal;
    k.colour = s.surface.colour * (1.0 - s.surface.metal);
    k.mirror = lerp(float3(s.surface.mirror), s.surface.colour, s.surface.metal);
    k.roughness = clamp(s.surface.roughness, 0.03, 1.0);
    k.chalk = s.surface.chalk;
    k.glow = s.surface.glow;
    return k;
}

// Off the surface by a part of a pixel, or a ray meets the face it comes from.
float3 off_surface(Hit h, float travelled, float3 way)
{
    float3 size = abs(h.place);
    float gap = max(5e-4 + 2e-6 * max(size.x, max(size.y, size.z)), 0.1 * frame.pixel * (travelled + h.distance));
    return h.place + h.normal * (dot(h.normal, way) < 0.0 ? -gap : gap);
}

// ---- a chance direction, more often where the surface sends more light, and how often it is chosen
float mirror_part(Skin s, float nv)
{
    float3 m = mirrored(s.mirror, nv, s.roughness);
    float a = max(m.r, max(m.g, m.b)), b = max(s.colour.r, max(s.colour.g, s.colour.b)) * (1.0 - a);
    return clamp(a / max(a + b, 1e-6), 0.15, 0.97);
}
float chance_of(Skin s, float3 l, float3 v)
{
    float nl = dot(s.normal, l), nv = max(dot(s.normal, v), 0.012);
    if (nl <= 0.0) return 0.0;
    float a = s.roughness * s.roughness, a2 = a * a;
    float3 h = normalize(l + v), x = cross(s.normal, h);
    float nh = saturate(dot(s.normal, h)), d = dot(x, x) + a2 * nh * nh;
    // facets seen from the eye: 1 / (4 nv) of the half vector's share, Smith for the eye alone
    float mirror = a2 / (PI * d * d) / (2.0 * (nv + sqrt(a2 + (1.0 - a2) * nv * nv)));
    return lerp(nl / PI, mirror, mirror_part(s, nv));
}
float3 chosen_way(Skin s, float3 v, float pick, float2 u)
{
    float3 a, b;
    frame_of(s.normal, a, b);
    float t = u.y * TURN, nv = max(dot(s.normal, v), 0.012);
    if (pick >= mirror_part(s, nv))
    {
        float r = sqrt(u.x);
        return normalize(a * (r * cos(t)) + b * (r * sin(t)) + s.normal * sqrt(max(0.0, 1.0 - u.x)));
    }
    // facets as the eye sees them: a cap of the sphere in stretched space (Dupuy and Benyoub 2023)
    float k = s.roughness * s.roughness;
    float3 e = normalize(float3(dot(v, a) * k, dot(v, b) * k, nv));
    float z = (1.0 - u.x) * (1.0 + e.z) - e.z, r = sqrt(saturate(1.0 - z * z));
    float3 h = float3(r * cos(t), r * sin(t), z) + e;
    h = normalize(float3(h.xy * k, max(h.z, 1e-6)));
    return reflect(-v, a * h.x + b * h.y + s.normal * h.z);
}
#endif
