// Hard rock: a few large faces cut a tall or a flat body. By its box and its values a boulder, a cliff or a needle.
#include "rendom/kit/parts.slang"

static const uint ROCK_PARTS = 5;

// One body on the foot of the box. Its faces touch a body that is an oval at the foot and a smaller one at the top, or cut
// a little into it.
float rockPart(float3 p, float3 half_size, float sharp, uint faces, float soft, uint seed)
{
    // no face lies outside the box, even where the seed has left a side open
    float d = max(abs(p.z) - half_size.z, max(abs(p.x) - half_size.x, abs(p.y) - half_size.y));
    float turn = 6.2831853 * chanceOf(seed, 0);
    for (uint i = 0; i < faces; i++)
    {
        // evenly around, each a little beside its place; more of them look up than down
        float around = turn + 2.3999632 * float(i) + 0.9 * (chanceOf(seed, 3 * i + 1) - 0.5);
        float up = lerp(-0.25, 0.8, (float(i) + chanceOf(seed, 3 * i + 2)) / float(faces));
        // on a tall body the faces stand steep
        up *= min(1.0, max(half_size.x, half_size.y) / half_size.z);
        float level = sqrt(1.0 - up * up);
        float3 n = float3(level * cos(around), level * sin(around), up);
        float oval = length(half_size.xy * n.xy);
        float top = oval * (1.0 - sharp) + half_size.z * n.z, reach = max(oval - half_size.z * n.z, top);
        // a steep face that cuts in takes much off the top, so it may take little
        reach -= chanceOf(seed, 3 * i + 3) * min(0.22 * oval, reach - top + 0.25 * half_size.z * abs(n.z));
        d = softMax(d, dot(n, p) - reach, soft);
    }
    return d;
}

float rock(float3 p, RockIn my)
{
    float3 half_size = 0.5 * my.size;
    uint parts = min(uint(max(my.parts, 1.0)), ROCK_PARTS), faces = uint(max(my.faces, 5.0));
    float d = 1e9;
    for (uint i = 0; i < parts; i++)
    {
        uint seed = randomOfElement(my.seed, 9000 + i);
        // the first is the highest and fills the box if it is alone; the others lean on it, lower and thinner
        float share = parts == 1 ? 1.0 : 0.62 - 0.05 * float(i);
        float3 own = half_size * float3(share, share, i == 0 ? 1.0 : 0.85 - 0.6 * chanceOf(seed, 9100));
        float around = 6.2831853 * (float(i) / float(parts) + 0.2 * chanceOf(seed, 9101));
        float2 aside = parts == 1 ? float2(0.0) : (half_size.xy - own.xy) * float2(cos(around), sin(around));
        float soft = 0.2 * (1.0 - 0.6 * my.sharp) * my.soft * min(own.x, min(own.y, own.z));
        d = min(d, rockPart(p - float3(aside, own.z - half_size.z), own, my.sharp, faces, soft, seed));
    }
    if (my.ledges <= 0.0) return d;
    // Beds of harder and softer stone, that stand out and step back. The steepest way in and out shortens the answer.
    float bed = 0.16 * min(half_size.z, max(half_size.x, half_size.y)), deep = 0.35 * my.ledges * bed;
    float at = max(p.z / bed + 1000.0, 0.0), low = floor(at), part = at - low;
    float in_by = lerp(chanceOf(my.seed, uint(low)), chanceOf(my.seed, uint(low) + 1), smoothstep(0.0, 1.0, part));
    return (d + deep * in_by) / (1.0 + 1.5 * deep / bed);
}
