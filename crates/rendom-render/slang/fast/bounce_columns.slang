#include "bounce_samples.slang"
#include "fast_gbuf.slang"

RWStructuredBuffer<BounceSample> bounce_out;
StructuredBuffer<FastHit> hits;
#if BOUNCE_FILTER
#define SHADOW_PARAMS_ONLY 1
#include "fast_shadows.slang"
StructuredBuffer<BounceSample> bounce_in;
#else
#include "fog.slang"
#include "fast_shadows.slang"
#include "sky_probe.slang"
StructuredBuffer<FastShown> shown;
StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Spot> spots;
#if TRACE_SURFACE_BOUNCE
#include "water_reflection.slang"
#endif
#if USE_LIGHT_GRID
#include "light_grid.slang"
#endif
#if MESHES
StructuredBuffer<uint> face_normals;
#endif

#include "hit_contact.slang"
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
        int2 axis = (sparams.edge_mode & 1u) == 0u ? int2(1, 0) : int2(0, 1);
        float3 sky = center.sky;
        float weights = 1.0;
        for (int i = -4; i <= 4; i++)
        {
            if (i == 0) continue;
            int2 p = int2(id.xy) + axis * i;
            if (any(p < 0) || any(p >= int2(size))) continue;
            uint other = uint(p.y) * size.x + uint(p.x);
            float w = bounceWeight(bounce_in[other].guide, guide.object, guide.distance, normal,
                                   guide.normal, point, guide.plane)
                * exp(-0.125 * float(i * i));
            sky += w * bounce_in[other].sky;
            weights += w;
        }
        center.sky = sky / weights;
    }
    bounce_out[at] = bounceForStore(center);
#else
    FastHit fhit = hits[slot];
    BounceSample sample = {};
    if (fhit.distance >= 0.0)
    {
        Hit hit = fastUnpackHitBasic(fhit);
        Shown surface = fastUnpackShown(shown[slot]);
        Skin skin = skin_of(surface);
        if (any(skin.colour > 1e-3))
        {
            uint face = 0u;
#if MESHES
            face = face_normals[slot];
#endif
            sample.sky = ambientProbe(stage[0], hit, skin, face, id.xy, normalize(frame.eye - hit.place));
            sample.guide.distance = hit.distance;
            sample.guide.normal = pack_normal(hit.normal);
            sample.guide.plane = dot(unpack_normal(sample.guide.normal), hit.place - frame.eye);
            sample.guide.object = receiverKey(hit);
        }
    }
    bounce_out[at] = bounceForStore(sample);
#endif
}
