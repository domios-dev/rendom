// What the passes of the dust share. The records are written in src/lib.rs in the same order.
#ifndef RENDOM_GRAIN
#define RENDOM_GRAIN

// How the grains of one object look at this moment.
struct Values
{
    float3 colour;    float bright;
    float size;       float glow;     float soft;      float streak;
    float forward;    float near;     float mirror;
    uint first;       // its first row in the joined buffers
    uint count;
    float thin;       // 0: a grain that shrinks gets smaller, 1: it stays as wide as at rest and gets fainter
    float screen_radius;
    uint padding;
};

// The light of one grain, once for each frame. 32 bytes.
struct Grain
{
    float3 own;       uint seen;        // light no shadow takes away; two half floats: what of `own` and of `lamp` reaches the eye
    float3 lamp;      uint mirrored;    // light of the lamp its shadow ray asks for; the same two for the eye in the water
};

// The camera at one moment. `right`, `middle` and `up` come from Camera::frame.
struct View
{
    float3 eye;       float lens;       // radius of the opening
    float3 right;     float focus;
    float3 middle;    float pixel;      // size of a pixel one metre away
    float3 up;        uint unused;
};

// Place in the picture in pixels, and the depth along the view axis.
float3 project(View v, uint2 size, float3 p)
{
    float3 right = normalize(v.right), up = normalize(v.up), to = p - v.eye;
    float depth = dot(to, cross(up, right));
    float3 flat = to / max(depth, 1e-6) - v.middle;
    float2 at = float2(0.5 + 0.5 * dot(flat, right) / length(v.right), 0.5 - 0.5 * dot(flat, up) / length(v.up));
    return float3(at * float2(size), depth);
}

float2 halves(uint x) { return float2(f16tof32(x), f16tof32(x >> 16)); }
uint pack(float2 x) { return f32tof16(x.x) | (f32tof16(x.y) << 16); }

// ---- sums in whole numbers
// Many threads add to one pixel, and the card finishes them in any order. Whole numbers give the same sum in every order.
// One sum has 64 bits in two words: a thread that sees the lower word run over adds one to the upper one, and how often
// it runs over does not depend on the order either.
static const float PARTS = 16777216.0;            // of light 1
static const float MOST = 255.0;                  // of one grain in one pixel
uint parts_of(float x) { return uint(clamp(x, 0.0, MOST) * PARTS + 0.5); }
float light_of(uint low, uint high) { return float(high) * 256.0 + float(low) / PARTS; }

static const float NOTHING = 1e30;                // a distance: there is nothing on the way
#endif
