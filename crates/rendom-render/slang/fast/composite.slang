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
Texture2D<float4> glow;
SamplerState linear_sampler;
RWStructuredBuffer<uint> result_rgba8;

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
    c = saturate(c);
    uint3 q = uint3(round(c * 255.0));
    result_rgba8[id.y * finish.size.x + id.x] = q.x | (q.y << 8u) | (q.z << 16u) | 0xff000000u;
}
#endif
