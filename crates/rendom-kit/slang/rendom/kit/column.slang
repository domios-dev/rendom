// A round column between a square foot and a square head, with flutes along the shaft.
#include "rendom/kit/parts.slang"

float column(float3 p, ColumnIn my)
{
    float half_height = 0.5 * my.size.z, wide = 0.5 * min(my.size.x, my.size.y), r = length(p.xy);
    float foot = 0.74 * wide, neck = foot * (1.0 - my.taper);
    float plate = min(0.28 * wide, 0.06 * my.size.z), ring = 0.9 * plate;
    float shaft = coneAt(r, p.z, -half_height, foot, half_height, neck);
    float count = floor(my.flutes);
    if (count >= 1.0 && my.deep > 0.0)
    {
        // round furrows that follow the shaft and run out before its ends
        float2 q = sectorOf(p.xy, count);
        float slope = (neck - foot) / my.size.z, at = foot + slope * (p.z + half_height);
        float radius = 0.42 * 6.2831853 * neck / count;
        float beside = length(float2(q.x, (q.y - at) / sqrt(1.0 + slope * slope) - (1.0 - my.deep) * radius)) - radius;
        float end = half_height - plate - 1.5 * ring;
        shaft = max(shaft, -max(beside, abs(p.z) - end));
    }
    float body = max(shaft, abs(p.z) - half_height);
    // foot and head: a plate, and a round ring on it
    float at = half_height - plate - 0.5 * ring;
    float low = length(float2(max(r - foot, 0.0), p.z + at)) - 0.5 * ring;
    float high = length(float2(max(r - neck, 0.0), p.z - at)) - 0.5 * ring;
    float plates = boxAt(float3(p.xy, abs(p.z) - half_height + 0.5 * plate), float3(wide, wide, 0.5 * plate));
    return min(min(body, plates), min(low, high));
}
