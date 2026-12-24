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
};
static const uint PARTS = 3;

// Borders between a pixel and those to its right and below, as sums over the samples.
struct Border
{
    float2 outline;   float2 joint;  // how often, for the pixel to the right and the one below
    float2 crease;    float jump;    float depth;
    float3 home;      float weight;  // home, jump and depth of the nearer side, times the weight
};
struct Air2 { float clear; float light; };
#endif
