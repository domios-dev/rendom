// A dome on a low round wall, flat, round or pointed as its box is high, with ribs.
#include "rendom/kit/parts.slang"

// The skin of a dome with this radius and rise, above the height 0; below it goes on as a round wall.
float domeAt(float r, float z, float radius, float rise)
{
    if (rise >= radius) return archAt(r, z, radius, rise);
    // a flat one is the cap of a larger ball
    float ball = (radius * radius + rise * rise) / (2.0 * rise);
    return max(length(float2(r, max(z + ball - rise, 0.0))) - ball, r - radius);
}

float dome(float3 p, DomeIn my)
{
    float half_height = 0.5 * my.size.z, wide = 0.5 * min(my.size.x, my.size.y), r = length(p.xy);
    float count = floor(my.ribs), deep = count >= 1.0 ? 0.08 * my.rib * wide : 0.0;
    float drum = my.drum * my.size.z, z = p.z + half_height - drum;
    float skin = domeAt(r, z, wide - deep, my.size.z - drum - deep);
    if (deep > 0.0)
    {
        float2 q = sectorOf(p.xy, count);
        float rib = max(domeAt(r, z, wide, my.size.z - drum), max(q.x - min(1.5 * deep, 0.8 * wide / count), -q.y));
        skin = min(skin, rib);
    }
    return max(skin, -p.z - half_height);
}
