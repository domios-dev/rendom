#ifndef RENDOM_BOUNCE_SAMPLES
#define RENDOM_BOUNCE_SAMPLES
#include "look.slang"
#include "tiles.slang"

struct BounceGuide
{
    float distance;
    float plane;
    uint object;
    uint normal;
};

struct BounceSample
{
    float3 sky;
    BounceGuide guide;
};

bool finiteBounce(BounceSample sample)
{
    return all(isfinite(sample.sky))
        && all(isfinite(float2(sample.guide.distance, sample.guide.plane)));
}

BounceSample bounceForStore(BounceSample sample)
{
    // An empty guide gives the sample zero weight in the filter and upsampler.
    if (finiteBounce(sample)) return sample;
    BounceSample empty = {};
    return empty;
}

uint2 bounceSize() { return (frame.size + 3u) / 4u; }

uint receiverKey(Hit h)
{
    if ((h.row & 0x80000000u) != 0u && h.row != NO_PIECE)
        return (h.object ^ (h.row * 2654435761u)) | 1u;
    return h.object;
}

float bounceWeight(BounceGuide sample, uint object, float distance, float3 normal, uint packed,
                   float3 point, float plane)
{
    if (sample.object == 0u || sample.object != object) return 0.0;
    float aligned = 1.0;
    float ndot = 1.0;
    if (sample.normal != packed)
    {
        float3 neighbour = unpack_normal(sample.normal);
        ndot = dot(neighbour, normal);
        aligned = smoothstep(0.90, 0.98, ndot);
        plane = dot(neighbour, point);
    }
    // Reject parallel steps and ledges even when they share an object and face normal,
    // while allowing 10-bit normal quantization (1/511 rad) and smooth curvature over
    // the 3D separation between grazing terrain samples.
    float sep = length(float2(4.0 * frame.pixel * distance, sample.distance - distance));
    float curve = sep * (0.003 + 0.5 * sqrt(max(0.0, 1.0 - ndot * ndot)));
    float above = abs(sample.plane - plane) / (0.012 + 0.5 * frame.pixel * distance + curve);
    return (1.0 - smoothstep(0.28, 1.0, above)) * aligned;
}
#endif
