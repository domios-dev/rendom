#include "bounce_samples.slang"

RWStructuredBuffer<BounceSample> bounce_out;
#if BOUNCE_FILTER
StructuredBuffer<BounceSample> bounce_in;
#else
#include "fog.slang"
#include "fast_shadows.slang"
#include "water_reflection.slang"
StructuredBuffer<Hit> hits;
StructuredBuffer<Shown> shown;
StructuredBuffer<LookStage> stage;
#endif

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 size = bounceSize();
    if (any(id.xy >= size)) return;
    uint at = id.y * size.x + id.x;
#if BOUNCE_FILTER
    BounceSample center = bounce_in[at];
    if (center.object != 0u)
    {
        float3 normal = unpack_normal(center.normal);
        float3 sum = center.colour;
        float weights = 1.0;
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++)
            {
                if (dx == 0 && dy == 0) continue;
                int2 p = int2(id.xy) + int2(dx, dy);
                if (any(p < 0) || any(p >= int2(size))) continue;
                BounceSample sample = bounce_in[uint(p.y) * size.x + uint(p.x)];
                float w = bounceWeight(sample, center.object, center.distance, normal)
                    / (1.0 + 0.2 * float(dx * dx + dy * dy));
                sum += w * sample.colour;
                weights += w;
            }
        center.colour = sum / weights;
    }
    bounce_out[at] = center;
#else
    uint2 pixel = min(id.xy * 4u + 2u, frame.size - 1u);
    uint slot = index_of(pixel);
    Hit hit = hits[slot];
    BounceSample sample = {};
    if (hit.distance >= 0.0)
    {
        Shown surface = shown[slot];
        Skin skin = skin_of(surface);
        if (any(skin.colour > 1e-3) && (surface.is_lamp & FAST_WATER) == 0u)
        {
            // A stable four-by-four distribution covers both sides of the
            // normal. The filter averages only samples on the same surface.
            uint phase = (id.x + 7u * id.y) & 15u;
            float2 pattern = (float2(phase, (phase * 11u) & 15u) + 0.5) / 16.0;
            if (surfaceBounce(stage[0], hit, skin, pattern, sample.colour))
            {
                sample.distance = hit.distance;
                sample.normal = pack_normal(hit.normal);
                sample.object = hit.object;
            }
        }
    }
    bounce_out[at] = sample;
#endif
}
