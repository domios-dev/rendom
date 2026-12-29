// The last pass: the film's own function over the finished picture.
import film;
import finished;
#include "film_picture.slang"

#if OUTPUT_INK_RAW
RWStructuredBuffer<float4> result_ink_raw;
#elif OUTPUT_U8
RWStructuredBuffer<uint> result_rgba8;
#else
RWStructuredBuffer<float3> result;
RWStructuredBuffer<float3> result_linear;
float to_linear(float v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= picture.size)) return;
    uint at = pictureIndex(int2(id.xy));
#if OUTPUT_INK_RAW
    result_ink_raw[at] = film_picture_ink_raw(id.xy, picture.moment);
#elif OUTPUT_U8
    float3 c = saturate(film_picture(id.xy, picture.moment));
    uint3 q = uint3(round(c * 255.0));
    result_rgba8[at] = q.x | (q.y << 8u) | (q.z << 16u) | 0xff000000u;
#else
    float3 c = saturate(film_picture(id.xy, picture.moment));
    result[at] = c;
    result_linear[at] = float3(to_linear(c.r), to_linear(c.g), to_linear(c.b));
#endif
}
