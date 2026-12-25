// The light that is missing in the fog before the first thing, because something stands in its way: the dark shafts.
// Each sample asks one point of the fog and hears yes or no, which is much grain for a thing that is soft by nature. So
// this light is summed apart, smoothed among neighbours whose first thing is as far away, and only then taken from the
// picture. Outlines stay sharp: over an edge the distance jumps. It uses this frame alone.
struct Shade { uint2 size; uint far; uint samples; };
ConstantBuffer<Shade> shade;
StructuredBuffer<float4> from;          // sum of the missing light; w: of the distances

uint at(int2 p) { return uint(p.y) * shade.size.x + uint(p.x); }

#if STEP
RWStructuredBuffer<float4> result;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= shade.size)) return;
    static const float NEAR[3] = { 0.375, 0.25, 0.0625 };
    int2 here = int2(id.xy);
    float4 own = from[at(here)];
    // near things are told apart by a few hundredths of their distance
    float apart = 0.04 * own.w + 1e-3 * float(shade.samples);
    float4 sum = float4(0.0);
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++)
        {
            int2 p = here + int2(x, y) * int(shade.far);
            if (any(p < 0) || any(p >= int2(shade.size))) continue;
            float4 other = from[at(p)];
            float off = (other.w - own.w) / apart;
            sum += float4(other.rgb, 1.0) * (NEAR[abs(x)] * NEAR[abs(y)] * exp(-off * off));
        }
    result[at(here)] = float4(sum.rgb / sum.w, own.w);
}
#else
RWStructuredBuffer<float3> sum;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= shade.size)) return;
    uint i = at(int2(id.xy));
    sum[i] = max(sum[i] - from[i].rgb, 0.0);
}
#endif
