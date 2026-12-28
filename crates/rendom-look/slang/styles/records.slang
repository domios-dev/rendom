// What the samples of a frame leave for the last pass. src/styles.rs holds the sizes.
#ifndef RENDOM_STYLE_RECORDS
#define RENDOM_STYLE_RECORDS

// One thing in one pixel. `away`: how often its piece was not at its place in the building., as sums over the samples that met it. A pixel keeps the first PARTS things.
struct Cell
{
    uint object;      uint row;      float away;     uint seed;
    float3 home;      float share;
    float3 normal;    float depth;
    float3 light;     float count;   // 0: nothing here
    float3 albedo;    uint flags;    // bit 0: material.water, bit 1: mirror-smooth, bit 2: emissive
};
static const uint PARTS = 3;

// Borders between a pixel and those to its right and below, as sums over the samples.
struct Border
{
    float2 outline;   float2 joint;  // how often, for the pixel to the right and the one below
    float2 crease;    float jump;    float depth;
    float3 home;      float weight;  // home, jump and depth of the nearer side, times the weight
};
// The width at which a piece shows: its middle side. A blade is as wide as it is wide, however long.
float width_of(float3 size) { return max(min(size.x, size.y), min(max(size.x, size.y), size.z)); }
// 0 for a piece narrower than about 3 pixels, 1 from 8 on. `pixels`: its width in the picture.
float drawn_alone(float pixels) { return smoothstep(3.0, 8.0, pixels); }

struct Air2 { float clear; float light; };

// Compact pre-filtered surface sample for fast bilateral macro smoothing (48 bytes).
struct MacroSample
{
    float3 normal;    float depth;
    float3 albedo;    float share;   // albedo stored in sRGB
    float3 light;     uint  object;
};

// Precomputed separable edge distances for fast half-res style pass (48 bytes, matches Edges).
struct FastEdges
{
    float outline;    float joint;    float crease;   float crowd;
    float grid;       float jump;     float depth;    float _pad;
    float3 home;      float _pad2;
};
#endif
