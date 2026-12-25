// Single bright dots in water and mirrors. One path of many met a window by way of a ripple; with endless samples that
// light would lie thinly over the pixels around. So it is laid there: what a pixel has above its second brightest
// neighbour goes to the mirrors around it. No light is lost. A streak or a clear image stays, because each of its
// pixels has two bright neighbours. Only light that came by way of a mirror is touched, so a bulb, a pane or a flake
// that the camera sees itself is not.
//
// Near pixels take only as much as nobody notices; the rest of a strong dot goes far and thin. Otherwise it would show
// as a square for one frame.
struct Calm { uint2 size; float share; uint samples; };
ConstantBuffer<Calm> calm;
StructuredBuffer<float4> mirrored;      // sum of the light in question; w: samples that met a mirror first

static const int NEAR = 2, FAR = 16;    // pixels to each side
static const float NOTICED = 0.1, NOTICED_DARK = 0.002;    // against the light there, and for each sample in the dark
bool inside(int2 p) { return all(p >= 0) && all(p < int2(calm.size)); }
uint at(int2 p) { return uint(p.y) * calm.size.x + uint(p.x); }
bool is_mirror(int2 p) { return inside(p) && mirrored[at(p)].w > 0.0; }
float bright(float3 c) { return max(c.r, max(c.g, c.b)); }
float weight(int far) { return exp(-float(far * far) / 98.0); }

// The weights of all mirrors in this row or column: a pixel divides by it what it gives, so all of it arrives.
float all_weights(int2 here, int2 way)
{
    float sum = 0.0;
    for (int i = -FAR; i <= FAR; i++) if (is_mirror(here + way * i)) sum += weight(i);
    return sum;
}

#if OVER
RWStructuredBuffer<float4> given;       // to each mirror close by; w: how many there are
RWStructuredBuffer<float4> thin;        // to all in a wide round; w: weights of its row

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= calm.size)) return;
    int2 here = int2(id.xy);
    float4 own = mirrored[at(here)];
    given[at(here)] = float4(0.0);
    thin[at(here)] = float4(0.0);
    float b = bright(own.rgb);
    if (own.w <= 0.0 || b <= 0.0) return;
    float first = 0.0, second = 0.0;
    uint others = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = here + int2(x, y);
            if ((x == 0 && y == 0) || !is_mirror(p)) continue;
            float c = bright(mirrored[at(p)].rgb);
            others++;
            if (c > first) { second = first; first = c; }
            else second = max(second, c);
        }
    // a mirror of a pixel or two has no neighbours to judge it by
    if (others < 3 || b <= second) return;
    float count = 0.0;
    for (int y = -NEAR; y <= NEAR; y++)
        for (int x = -NEAR; x <= NEAR; x++) if (is_mirror(here + int2(x, y))) count += 1.0;
    float over = calm.share * (b - second), close = min(over, count * (NOTICED * second + NOTICED_DARK * float(calm.samples)));
    given[at(here)] = float4(own.rgb * (close / (b * count)), count);
    if (over > close) thin[at(here)] = float4(own.rgb * ((over - close) / b), all_weights(here, int2(1, 0)));
}
#endif

#if ROW
StructuredBuffer<float4> thin;
RWStructuredBuffer<float4> row;         // w: weights of its column

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= calm.size)) return;
    int2 here = int2(id.xy);
    row[at(here)] = float4(0.0);
    if (!is_mirror(here)) return;
    float3 sum = float3(0.0);
    for (int i = -FAR; i <= FAR; i++)
    {
        int2 p = here + int2(i, 0);
        if (!inside(p) || thin[at(p)].w <= 0.0) continue;
        sum += thin[at(p)].rgb * (weight(i) / thin[at(p)].w);
    }
    if (any(sum > 0.0)) row[at(here)] = float4(sum, all_weights(here, int2(0, 1)));
}
#endif

#if END
StructuredBuffer<float4> given;
StructuredBuffer<float4> thin;
StructuredBuffer<float4> row;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= calm.size)) return;
    int2 here = int2(id.xy);
    if (!is_mirror(here)) return;
    float3 got = -(given[at(here)].rgb * given[at(here)].w + thin[at(here)].rgb);
    for (int y = -NEAR; y <= NEAR; y++)
        for (int x = -NEAR; x <= NEAR; x++) if (inside(here + int2(x, y))) got += given[at(here + int2(x, y))].rgb;
    for (int i = -FAR; i <= FAR; i++)
    {
        int2 p = here + int2(0, i);
        if (inside(p) && row[at(p)].w > 0.0) got += row[at(p)].rgb * (weight(i) / row[at(p)].w);
    }
    // a rounding error must not leave light below 0
    sum[at(here)] = max(sum[at(here)] + got, 0.0);
}
#endif
