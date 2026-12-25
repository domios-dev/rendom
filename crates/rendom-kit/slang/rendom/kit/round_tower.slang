// A round tower with a crown that juts out and battlements around it.
#include "rendom/kit/parts.slang"

float round_tower(float3 p, RoundTowerIn my)
{
    float half_height = 0.5 * my.size.z, wide = 0.5 * min(my.size.x, my.size.y), r = length(p.xy);
    // the widest part, foot or crown, fills the box
    float foot = wide / max(1.0, (1.0 - my.taper) * (1.0 + my.crown)), neck = foot * (1.0 - my.taper);
    float out_r = neck * (1.0 + my.crown), in_r = 0.78 * neck;
    float merlon = my.crenels >= 1.0 ? min(0.45 * neck, 0.3 * my.size.z) : 0.0;
    float crown = min(0.7 * neck, 0.3 * my.size.z), top = half_height - merlon;
    float body = max(coneAt(r, p.z, -half_height, foot, half_height, neck), slabAt(p.z, -half_height, top));
    // the crown leans outward from the wall, so it needs nothing to stand on
    float ring = max(coneAt(r, p.z, top - crown, neck, top - 0.6 * crown, out_r), r - out_r);
    body = min(body, max(ring, slabAt(p.z, top - crown, top)));
    if (merlon <= 0.0) return body;
    float count = floor(my.crenels);
    float2 q = sectorOf(p.xy, count);
    // the gap is in the middle of a sector, a little narrower than what stands beside it
    float gap = max(q.x - 0.42 * 3.1415927 * in_r / count, -q.y);
    float wall = max(max(r - out_r, in_r - r), slabAt(p.z, top - 0.01 * neck, half_height));
    return min(body, max(wall, -gap));
}
