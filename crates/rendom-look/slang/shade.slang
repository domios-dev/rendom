// The light that is missing in the fog before the first thing, because something stands in its way: the dark shafts.
// Each sample asks one point of the fog and hears yes or no, which is much grain for a thing that is soft by nature. So
// this light is summed apart, smoothed among neighbours whose first thing is as far away, and only then taken from the
// picture. Outlines stay sharp: over an edge the distance jumps. It uses this frame alone.
struct Shade { uint2 size; uint far; uint samples; float strong; };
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
    // the widest round only mixes shadows that are about as deep: it takes the slow boiling out of wide ones and leaves
    // the borders of thin ones alone
    static const float3 EYE = float3(0.2126, 0.7152, 0.0722);
    float deep = dot(own.rgb, EYE), like = shade.far >= 16 ? 0.12 * deep + 1e-6 * float(shade.samples) : 1e30;
    float4 sum = float4(0.0);
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++)
        {
            int2 p = here + int2(x, y) * int(shade.far);
            if (any(p < 0) || any(p >= int2(shade.size))) continue;
            float4 other = from[at(p)];
            float off = (other.w - own.w) / apart, unlike = (dot(other.rgb, EYE) - deep) / like;
            sum += float4(other.rgb, 1.0) * (NEAR[abs(x)] * NEAR[abs(y)] * exp(-off * off - unlike * unlike));
        }
    result[at(here)] = float4(sum.rgb / sum.w, own.w);
}
#else
StructuredBuffer<float> shone;          // sum of all light of that kind, as brightness
RWStructuredBuffer<float3> sum;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= shade.size)) return;
    uint i = at(int2(id.xy));
    float3 hidden = from[i].rgb;
    float b = dot(hidden, float3(0.2126, 0.7152, 0.0722));
    // where next to nothing is missing there is nothing to deepen, and nothing to divide by
    if (shade.strong > 1.0 && b > 1e-4 * shone[i] && shone[i] > 1e-9)
    {
        // chosen, not calculated: a thin shadow counts more often, a full one stays what it is
        float part = saturate(b / shone[i]);
        hidden *= (1.0 - pow(1.0 - part, shade.strong)) / part;
    }
    sum[i] = max(sum[i] - hidden, 0.0);
}
#endif
