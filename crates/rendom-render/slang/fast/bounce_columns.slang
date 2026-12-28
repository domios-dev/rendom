#include "bounce_samples.slang"

RWStructuredBuffer<BounceSample> bounce_out;
StructuredBuffer<Hit> hits;
#if BOUNCE_FILTER
StructuredBuffer<BounceSample> bounce_in;
#else
#include "fog.slang"
#include "fast_shadows.slang"
#include "sky_probe.slang"
#if TRACE_SURFACE_BOUNCE
#include "water_reflection.slang"
#endif
StructuredBuffer<Shown> shown;
StructuredBuffer<LookStage> stage;
#if MESHES
StructuredBuffer<uint> face_normals;
#endif
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = bounceSize();
    if (any(id.xy >= size)) return;
    uint at = id.y * size.x + id.x;
    uint2 pixel = min(id.xy * 4u + 2u, frame.size - 1u);
    uint slot = index_of(pixel);
#if BOUNCE_FILTER
    BounceSample center = bounce_in[at];
    if (center.guide.object != 0u)
    {
        BounceGuide guide = center.guide;
        float3 normal = unpack_normal(guide.normal);
        float3 point = hits[slot].place - frame.eye;
        float4 sky = center.sky;
        float4 bounce = center.bounce;
        float weights = 1.0;
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++)
            {
                int radius2 = dx * dx + dy * dy;
                if (radius2 == 0 || radius2 > 4) continue;
                int2 p = int2(id.xy) + int2(dx, dy);
                if (any(p < 0) || any(p >= int2(size))) continue;
                uint other = uint(p.y) * size.x + uint(p.x);
                float w = bounceWeight(bounce_in[other].guide, guide.object, guide.distance, normal, guide.normal, point, guide.plane)
                    / (1.0 + 0.2 * float(radius2));
                sky += w * bounce_in[other].sky;
#if TRACE_SURFACE_BOUNCE
                bounce += w * bounce_in[other].bounce;
#endif
                weights += w;
            }
        center.sky = sky / weights;
#if TRACE_SURFACE_BOUNCE
        center.bounce.rgb = bounce.rgb / max(bounce.w, 1e-6) * center.bounce.w;
#endif
    }
    bounce_out[at] = center;
#else
    Hit hit = hits[slot];
    BounceSample sample = {};
    if (hit.distance >= 0.0)
    {
        Shown surface = shown[slot];
        Skin skin = skin_of(surface);
        if (any(skin.colour > 1e-3))
        {
            uint face = 0u;
#if MESHES
            face = face_normals[slot];
#endif
            sample.sky = skyProbe(stage[0], hit, skin.normal, face);
            sample.guide.distance = hit.distance;
            sample.guide.normal = pack_normal(hit.normal);
            sample.guide.plane = dot(unpack_normal(sample.guide.normal), hit.place - frame.eye);
            sample.guide.object = hit.object;
#if TRACE_SURFACE_BOUNCE
            if (sparams.surface_bounce != 0u && (surface.is_lamp & FAST_WATER) == 0u)
            {
                // This distribution stays on the material as the camera moves.
                float2 pattern = frac(float2(
                    dot(hit.pattern_point, float3(2.1, 3.7, 5.3)),
                    dot(hit.pattern_point, float3(4.7, -2.3, 3.1))) + 0.5);
                float3 colour;
                if (surfaceBounce(stage[0], hit, skin, pattern, colour))
                    sample.bounce = float4(colour, 1.0);
            }
#endif
        }
    }
    bounce_out[at] = sample;
#endif
}
