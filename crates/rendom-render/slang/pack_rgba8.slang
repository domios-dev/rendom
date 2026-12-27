// Packs the finished sRGB float3 picture buffer into 8-bit RGBA on the GPU.
// TO_IMAGE=1 writes directly into a Format::Rgba8 storage image (zero readback for Vulkan swapchain).
// TO_IMAGE=0 packs 4 bytes per pixel into a storage buffer (fast 8-bit readback for NVENC video pipe).

struct Params
{
    uint2 size;
};

[[vk::push_constant]] ConstantBuffer<Params> params;
StructuredBuffer<float3> picture;

#if TO_IMAGE
RWTexture2D<float4> out_image;
#else
RWStructuredBuffer<uint> out_u8;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint at = id.y * params.size.x + id.x;
    float3 raw = picture[at];
    float3 c = select(isnan(raw), float3(0.0), clamp(raw, 0.0, 1.0));
#if TO_IMAGE
    out_image[id.xy] = float4(c, 1.0);
#else
    uint3 q = uint3(round(c * 255.0));
    out_u8[at] = q.x | (q.y << 8) | (q.z << 16) | (255u << 24);
#endif
}
