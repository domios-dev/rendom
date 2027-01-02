// Shared `PlaneRest` layout for Fast raster, resolve, shadow, and reflection passes.
#ifndef RENDOM_FAST_SHADOW_TYPES
#define RENDOM_FAST_SHADOW_TYPES

struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;
};

#endif
