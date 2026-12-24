// Forged iron: hammer marks, bare metal and dark scale.
#ifndef RENDOM_METAL
#define RENDOM_METAL
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"
#include "rendom/shading/surface.slang"

// Metal at one point. point, normal, pixel and seed as for `stone`.
Skin metal(float3 point, float3 normal, float pixel, uint seed, Metal m)
{
    // blows over blows: large marks with smaller ones across them
    static const float3 UP = float3(0, 0, 1);
    float none;
    Relief marks = bent_facets(point, m.hammer_size, m.hammer_edge, 0.0, UP, 1.0, pixel, 701, none) * (0.65 * m.hammer_depth)
        + bent_facets(point + 3.3, 0.57 * m.hammer_size, m.hammer_edge, 0.0, UP, 1.0, pixel, 721, none) * (0.35 * m.hammer_depth)
        + bumps(point, 0.4 * m.hammer_size, 0.5, 0.3, 6, pixel, 741) * (0.05 * m.hammer_depth);
    float cloud = bumps(point, m.scale_size, 0.6, 0.0, 6, pixel, 711).height;
    // scale stays in the hollows, the high places are rubbed bare
    float hollow = -marks.height / max(1e-6, m.hammer_depth);
    float covered = smoothstep(-0.55, 0.55, cloud + 0.35 * hollow + 2.0 * (m.scale - 0.5));
    Skin o;
    o.normal = normalize(normal - (marks.slope - normal * dot(normal, marks.slope)));
    float tone = 1.0 + m.tone_spread * (2.0 * piece_random(seed, 11) - 1.0);
    o.colour = m.scale_colour * (tone * covered);
    o.mirror = saturate(lerp(m.colour * tone, float3(0.045), covered));
    o.roughness = widen(clamp(lerp(m.roughness, m.scale_roughness, covered) + m.roughness_spread * cloud, 0.03, 1.0), marks.lost);
    o.chalk = 0.3 * covered;
    o.glow = float3(0.0);
    return o;
}
#endif
