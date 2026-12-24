// The finish of a picture, in four small passes around the functions of `post.slang`.
#include "rendom/shading/post.slang"

struct Finish { uint2 size; uint2 small_size; uint frame; float scale; uint way; };
ConstantBuffer<Finish> finish;
Texture2D<float4> picture;
RWTexture2D<float4> result;

#ifdef SMALL
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (all(id.xy < finish.small_size)) result[id.xy] = float4(shrink(picture, finish.size, id.xy, finish.small_size) * finish.scale, 1.0);
}
#endif

#ifdef BLUR
StructuredBuffer<Look> look;
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= finish.small_size)) return;
    Post p = look[0].post;
    uint ring = finish.way / 2;
    float width = (ring == 0 ? p.bloom_small : ring == 1 ? p.bloom_middle : p.bloom_wide) * float(finish.small_size.y);
    int2 way = (finish.way & 1) == 0 ? int2(1, 0) : int2(0, 1);
    result[id.xy] = float4(spread(picture, finish.small_size, id.xy, way, width), 1.0);
}
#endif

#ifdef LAST
StructuredBuffer<Look> look;
Texture2D<float4> glow0;
Texture2D<float4> glow1;
Texture2D<float4> glow2;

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
    Post p = look[0].post;
    float3 c = picture[id.xy].rgb * finish.scale;
    float2 at = (float2(id.xy) + 0.5) / float2(finish.size);
    float3 w = bloom_weights(p);
    c = with_bloom(c, w.x * between(glow0, at) + w.y * between(glow1, at) + w.z * between(glow2, at), p);
    c = encode(tone_curve(c, p));
    result[id.xy] = float4(saturate(with_grain(c, grain(id.xy, float(finish.size.y), finish.frame, p), p)), 1.0);
}
#endif
