// 4x MSAA edge resolve + fast finish (bloom + tone curve + grain -> packed RGBA8 or RGB32F).
#include "rendom/shading/post.slang"

#if COMPOSITE
#if POINTS
#include "grain.slang"
StructuredBuffer<uint> dust_low;
StructuredBuffer<uint> dust_high;
#endif
struct CompParams
{
    uint2 size;
    uint write_linear;
    uint _pad;
};
ConstantBuffer<CompParams> cparams;

StructuredBuffer<uint4> msaa_meta;
StructuredBuffer<float3> primary_light;
StructuredBuffer<float3> edge_light;
RWTexture2D<float4> mean_image;
RWStructuredBuffer<float3> linear_out;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= cparams.size)) return;
    uint at = id.y * cparams.size.x + id.x;
    uint4 meta = msaa_meta[at];
    uint packed = meta.x;
    uint unique_count = packed >> 16u;
    float3 c = primary_light[at];
    if (unique_count > 1u)
    {
        float w0 = float(packed & 0xfu);
        float3 acc = c * w0;
        if (unique_count > 1u) acc += edge_light[meta.y] * float((packed >> 4u) & 0xfu);
        if (unique_count > 2u) acc += edge_light[meta.z] * float((packed >> 8u) & 0xfu);
        if (unique_count > 3u) acc += edge_light[meta.w] * float((packed >> 12u) & 0xfu);
        c = acc * 0.25;
    }
#if POINTS
    for (uint i = 0u; i < 3u; i++)
        c[i] += light_of(dust_low[3 * at + i], dust_high[3 * at + i]);
#endif
    mean_image[id.xy] = float4(c, 1.0);
    if (cparams.write_linear != 0u) linear_out[at] = c;
}
#endif

#if FINISH_U8
struct Finish { uint2 size; uint2 small_size; uint frame; float share; uint way; };
ConstantBuffer<Finish> finish;

Texture2D<float4> picture;
StructuredBuffer<Post> post;
Texture2D<float4> glow0;
Texture2D<float4> glow1;
Texture2D<float4> glow2;
RWStructuredBuffer<uint> result_rgba8;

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
    c = saturate(with_grain(c, grain(id.xy, float(finish.size.y), finish.frame, p), p));
    uint3 q = uint3(round(c * 255.0));
    result_rgba8[id.y * finish.size.x + id.x] = q.x | (q.y << 8u) | (q.z << 16u) | 0xff000000u;
}
#endif
