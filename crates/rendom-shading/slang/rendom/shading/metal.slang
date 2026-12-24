// Forged iron: hammer marks, bare metal and dark scale.
#ifndef RENDOM_METAL
#define RENDOM_METAL
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"
#include "rendom/shading/surface.slang"

// Metal at one point. point, normal, pixel and seed as for `stone`.
Skin metal(float3 point, float3 normal, float pixel, uint seed, Metal m)
{
    Relief marks = facets(point, m.hammer_size, m.hammer_edge, pixel, 701) * m.hammer_depth;
    float cloud = bumps(point, m.scale_size, 0.6, 0.0, 6, pixel, 711).height;
    // scale stays in the hollows, the high places are rubbed bare
    float hollow = -marks.height / max(1e-6, m.hammer_depth);
    float covered = smoothstep(-0.55, 0.55, cloud + 0.35 * hollow + 2.0 * (m.scale - 0.5));
    Skin o;
    o.normal = normalize(normal - (marks.slope - normal * dot(normal, marks.slope)));
    float tone = 1.0 + m.tone_spread * (2.0 * piece_random(seed, 11) - 1.0);
    o.color = m.scale_color * (tone * covered);
    o.mirror = saturate(lerp(m.color * tone, float3(0.045), covered));
    o.roughness = widen(clamp(lerp(m.roughness, m.scale_roughness, covered) + m.roughness_spread * cloud, 0.03, 1.0), marks.lost);
    o.chalk = 0.3 * covered;
    o.glow = float3(0.0);
    return o;
}
#endif
