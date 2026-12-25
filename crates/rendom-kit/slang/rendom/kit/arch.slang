// A wall with an arched way through it, round or pointed, and a frame that stands out around the opening.
#include "rendom/kit/parts.slang"

float arch(float3 p, ArchIn my)
{
    float3 half_size = 0.5 * my.size;
    float half_width = my.opening * half_size.x, high = my.height * my.size.z;
    // a low opening is wide only as far as it can be round
    half_width = min(half_width, high);
    float rise = min(half_width * (1.0 + my.pointed), high);
    float way = archAt(abs(p.x), p.z + half_size.z - (high - rise), half_width, rise);
    float frame = my.frame * half_width;
    // the wall steps back behind its frame
    float3 wall = half_size - float3(0.0, frame > 0.0 ? 0.12 * half_size.y : 0.0, 0.0);
    float body = boxAt(p, wall);
    if (frame > 0.0) body = min(body, max(way - frame, boxAt(p, half_size)));
    return max(body, -way);
}
