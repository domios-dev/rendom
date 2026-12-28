// Packs the finished sRGB float3 picture buffer into 8-bit RGBA on the GPU.
// TO_IMAGE=1 writes directly into a Format::Rgba8 storage image (zero readback for Vulkan swapchain).
// TO_IMAGE=2 retains all 16 bits of the PNG picture in the window's source image.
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
#if TO_IMAGE == 2
    float3 scaled = c * 65535.0;
    float3 low = floor(scaled);
    // Match for_file's half-up rounding, including values within one float of a tie.
    float3 whole = low + select(scaled - low >= 0.5, 1.0, 0.0);
    out_image[id.xy] = float4(whole / 65535.0, 1.0);
#elif TO_IMAGE
    float3 scaled = c * 255.0;
    float3 low = floor(scaled);
    // Match to_srgb_rgb8's half-up rounding so play matches rendom frame bit for bit.
    float3 whole = low + select(scaled - low >= 0.5, 1.0, 0.0);
    out_image[id.xy] = float4(whole / 255.0, 1.0);
#else
    uint3 q = uint3(round(c * 255.0));
    out_u8[at] = q.x | (q.y << 8) | (q.z << 16) | (255u << 24);
#endif
}
