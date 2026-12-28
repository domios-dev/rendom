#include "bounce_samples.slang"

RWStructuredBuffer<BounceSample> bounce_out;
StructuredBuffer<Hit> hits;
#if BOUNCE_FILTER
#define SHADOW_PARAMS_ONLY 1
#include "fast_shadows.slang"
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

// Cosine-weighted hemisphere quadrature. Rotate the strata across neighbouring
// grid cells with a fixed pattern so a still never changes its lighting.
float3 ambientProbe(LookStage st, Hit h, Skin skin, uint packed_face, uint2 cell, bool painted)
{
    float3 tangent, bitangent;
    float3 normal = skin.normal;
    frame_of(normal, tangent, bitangent);
    float angle = 1.5 * sin(dot(h.pattern_point, float3(1.7, 2.3, 2.9)));
    if (painted)
        angle = TURN * frac(dot(float2(cell), float2(0.75487766, 0.56984029)));
    float2 axis = float2(cos(angle), sin(angle));
    float3 sky = 0.0;
    float local = 0.0;
#if MESHES
    if (packed_face == LOD_RECEIVER_FACE)
        local = min(0.02, 0.5 * frame.pixel * h.distance);
#endif
    float reach = 30.0;
    uint count = painted ? 4u : 2u;
    for (uint i = 0u; i < count; i++)
    {
        float r2 = (float(i) + 0.5) / float(count);
        float3 way = sqrt(r2) * (axis.x * tangent + axis.y * bitangent) + sqrt(1.0 - r2) * normal;
        float distance = skyBlockerDistance(h, way, reach, local);
        if (distance >= reach)
        {
            sky += ambientSky(st, way);
        }
        else
        {
            float3 returned = st.sky.fill * 0.25;
#if TRACE_SURFACE_BOUNCE
            if (sparams.surface_bounce != 0u)
            {
                // Recover the material at the same blocker the sky ray met.
                // Keep the search close to its distance, past any LOD self-hit.
                float gap = max(0.001, 1e-4 * distance);
                float3 from = off_surface(h, 0.0, way);
                RayDesc ray = {from, max(0.0, distance - gap), way, distance + gap};
                WaterReflectionHit hit = reflect_scene(ray, SHADOW_MASK);
                if (hit.object != 0u)
                {
                    returned = bounceReturn(st, h, from, way, hit);
                    if (painted)
                    {
                        // Final caps the contribution after the receiving
                        // material's throughput, separately for each path.
                        float3 transport = skin.colour * returned;
                        float peak = max(transport.r, max(transport.g, transport.b));
                        returned *= min(1.0, st.sampling.dots / max(peak, 1e-6));
                    }
                }
            }
#endif
            // Radiance from a visible face does not fall off with distance.
            sky += painted ? returned : returned * smoothstep(0.0, 0.6, distance);
        }
        axis = painted ? float2(-axis.y, axis.x) : -axis;
    }
    return sky / float(count);
}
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
        float3 sky = center.sky;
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
                float w = bounceWeight(bounce_in[other].guide, guide.object, guide.distance, normal,
                                       guide.normal, point, guide.plane, sparams.soft_shadows.x == NONE)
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
    bounce_out[at] = bounceForStore(center);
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
            LookStage st = stage[0];
            bool painted = false;
#if TRACE_SURFACE_BOUNCE
            // A sub-white path limit asks Final to suppress concentrated
            // returns. For painted looks, apply it before averaging the
            // hemisphere and skip the separate approximation of ground spill.
            if (sparams.surface_bounce != 0u && st.sampling.dots < 1.0)
            {
                uint object = bounceObject(refl_named, hit.object);
                if (object < frame.objects)
                {
                    uint family = refl_named[object].family;
                    painted = family >= 5u && family < 1000u;
                }
            }
#endif
            sample.sky = ambientProbe(st, hit, skin, face, id.xy, painted);
            sample.guide.distance = hit.distance;
            sample.guide.normal = pack_normal(hit.normal);
            sample.guide.plane = dot(unpack_normal(sample.guide.normal), hit.place - frame.eye);
            sample.guide.object = receiverKey(hit);
#if TRACE_SURFACE_BOUNCE
            if (!painted && sparams.surface_bounce != 0u && (surface.is_lamp & FAST_WATER) == 0u)
            {
                // This distribution stays on the material as the camera moves.
                float2 pattern = frac(float2(
                    dot(hit.pattern_point, float3(2.1, 3.7, 5.3)),
                    dot(hit.pattern_point, float3(4.7, -2.3, 3.1))) + 0.5);
                float3 colour;
                if (surfaceBounce(st, hit, skin, pattern, colour))
                    sample.bounce = float4(colour, 1.0);
            }
#endif
        }
    }
    bounce_out[at] = bounceForStore(sample);
#endif
}
