// The last pass: the film's own function over the finished picture.
import film;
import finished;
#include "film_picture.slang"
RWStructuredBuffer<float3> result;
RWStructuredBuffer<float3> result_linear;

float to_linear(float v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= picture.size)) return;
    float3 c = saturate(film_picture(id.xy, picture.moment));
    uint at = pictureIndex(int2(id.xy));
    result[at] = c;
    result_linear[at] = float3(to_linear(c.r), to_linear(c.g), to_linear(c.b));
}
