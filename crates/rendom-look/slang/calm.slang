// Single bright dots in water and mirrors. One path of many met a window by way of a ripple; with endless samples that
// light would lie thinly over the pixels around. So it is laid there: what a pixel has above its second brightest
// neighbour goes in equal parts to all mirrors around it. No light is lost. A streak or a clear image stays, because
// each of its pixels has two bright neighbours. Only light that came by way of a mirror is touched, so a bulb, a pane
// or a flake that the camera sees itself is not.
struct Calm { uint2 size; float share; };
ConstantBuffer<Calm> calm;
StructuredBuffer<float4> mirrored;      // sum of the light in question; w: samples that met a mirror first

static const int FAR = 2;               // pixels to each side
bool inside(int2 p) { return all(p >= 0) && all(p < int2(calm.size)); }
uint at(int2 p) { return uint(p.y) * calm.size.x + uint(p.x); }
float bright(float3 c) { return max(c.r, max(c.g, c.b)); }

#if OVER
// What each pixel gives to each mirror around it, itself among them.
RWStructuredBuffer<float3> given;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= calm.size)) return;
    int2 here = int2(id.xy);
    float4 own = mirrored[at(here)];
    given[at(here)] = float3(0.0);
    float b = bright(own.rgb);
    if (own.w <= 0.0 || b <= 0.0) return;
    float first = 0.0, second = 0.0;
    uint others = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = here + int2(x, y);
            if ((x == 0 && y == 0) || !inside(p) || mirrored[at(p)].w <= 0.0) continue;
            float c = bright(mirrored[at(p)].rgb);
            others++;
            if (c > first) { second = first; first = c; }
            else second = max(second, c);
        }
    // a mirror of a pixel or two has no neighbours to judge it by
    if (others < 3 || b <= second) return;
    float count = 0.0;
    for (int y = -FAR; y <= FAR; y++)
        for (int x = -FAR; x <= FAR; x++)
            if (inside(here + int2(x, y)) && mirrored[at(here + int2(x, y))].w > 0.0) count += 1.0;
    given[at(here)] = own.rgb * (calm.share * (1.0 - second / b) / count);
}
#else
StructuredBuffer<float3> given;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= calm.size)) return;
    int2 here = int2(id.xy);
    if (mirrored[at(here)].w <= 0.0) return;
    float3 got = float3(0.0);
    float count = 0.0;
    for (int y = -FAR; y <= FAR; y++)
        for (int x = -FAR; x <= FAR; x++)
        {
            int2 p = here + int2(x, y);
            if (!inside(p) || mirrored[at(p)].w <= 0.0) continue;
            got += given[at(p)];
            count += 1.0;
        }
    // a rounding error must not leave light below 0
    sum[at(here)] = max(sum[at(here)] + got - given[at(here)] * count, 0.0);
}
#endif
