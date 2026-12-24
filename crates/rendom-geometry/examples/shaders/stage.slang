// What the three passes of the example share. Its light is only there to show the geometry.
import hit;
import random;

struct Paint
{
    uint object;
    float mirror;      // share of the light that is reflected
    float check;       // edge of a check pattern in the stone, 0: none
    float tint;        // how much one piece differs from the next
    float3 colour;
    float unused2;
};

struct StageParams
{
    float3 eye;
    uint parallel;     // all rays run the same way; the frame then is in metres
    float3 right;
    uint sample;
    float3 middle;
    uint samples;
    float3 up;
    uint frame;
    float3 sun;
    uint paints;
    uint2 size;
    uint last;         // no more reflections after this one
    uint first;        // camera rays, not reflections
};
[[vk::push_constant]] ConstantBuffer<StageParams> params;
