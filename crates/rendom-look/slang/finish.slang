// From the sum of all samples to the picture: divide, glow around bright places, tone curve, grain.
#include "rendom/shading/post.slang"

struct Finish { uint2 size; uint2 small_size; uint frame; float share; uint way; };
ConstantBuffer<Finish> finish;

#if DIVIDE
StructuredBuffer<float3> sum;
StructuredBuffer<float> share_sum;
RWStructuredBuffer<float> share;
RWTexture2D<float4> result;
RWStructuredBuffer<float3> linear;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.size)) return;
    uint at = id.y * finish.size.x + id.x;
    linear[at] = sum[at] * finish.share;
    share[at] = share_sum[at] * finish.share;
    result[id.xy] = float4(linear[at], 1.0);
}
#endif

#if SMALL
Texture2D<float4> picture;
RWTexture2D<float4> result;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (all(id.xy < finish.small_size)) result[id.xy] = float4(shrink(picture, finish.size, id.xy, finish.small_size), 1.0);
}
#endif

#if BLUR
Texture2D<float4> picture;
RWTexture2D<float4> result;
StructuredBuffer<Post> post;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.small_size)) return;
    Post p = post[0];
    uint ring = finish.way / 2;
    float width = (ring == 0 ? p.bloom_small : ring == 1 ? p.bloom_middle : p.bloom_wide) * float(finish.small_size.y);
    int2 way = (finish.way & 1) == 0 ? int2(1, 0) : int2(0, 1);
    result[id.xy] = float4(spread(picture, finish.small_size, id.xy, way, width), 1.0);
}
#endif

#if LAST
Texture2D<float4> picture;
StructuredBuffer<Post> post;
Texture2D<float4> glow0;
Texture2D<float4> glow1;
Texture2D<float4> glow2;
RWStructuredBuffer<float3> result;

// between four pixels of the small picture
float3 between(Texture2D<float4> t, float2 at)
{
    float2 q = clamp(at * float2(finish.small_size) - 0.5, float2(0.0), float2(finish.small_size) - 1.0);
    uint2 a = uint2(q), b = min(a + 1, finish.small_size - 1);
    float2 f = q - float2(a);
    return lerp(lerp(t[a].rgb, t[uint2(b.x, a.y)].rgb, f.x), lerp(t[uint2(a.x, b.y)].rgb, t[b].rgb, f.x), f.y);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.size)) return;
    Post p = post[0];
    float3 c = picture[id.xy].rgb;
    float2 at = (float2(id.xy) + 0.5) / float2(finish.size);
    float3 w = bloom_weights(p);
    c = with_bloom(c, w.x * between(glow0, at) + w.y * between(glow1, at) + w.z * between(glow2, at), p);
    c = encode(tone_curve(c, p));
    result[id.y * finish.size.x + id.x] = saturate(with_grain(c, grain(id.xy, float(finish.size.y), finish.frame, p), p));
}
#endif

#if COMBINE_GLOW
StructuredBuffer<Post> post;
Texture2D<float4> glow0;
Texture2D<float4> glow1;
Texture2D<float4> glow2;
RWTexture2D<float4> result;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.small_size)) return;
    float3 w = bloom_weights(post[0]);
    float3 g = w.x * glow0[id.xy].rgb + w.y * glow1[id.xy].rgb + w.z * glow2[id.xy].rgb;
    result[id.xy] = float4(g, 1.0);
}
#endif

#if LAST_COMBINED
Texture2D<float4> picture;
StructuredBuffer<Post> post;
Texture2D<float4> glow;
SamplerState linear_sampler;
RWStructuredBuffer<float3> result;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.size)) return;
    Post p = post[0];
    float3 c = picture[id.xy].rgb;
    if (p.bloom > 0.0)
    {
        float2 at = (float2(id.xy) + 0.5) / float2(finish.size);
        c = with_bloom(c, glow.SampleLevel(linear_sampler, at, 0.0).rgb, p);
    }
    c = encode(tone_curve(c, p));
    if (p.grain > 0.0)
        c = with_grain(c, grain(id.xy, float(finish.size.y), finish.frame, p), p);
    result[id.y * finish.size.x + id.x] = saturate(c);
}
#endif
