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
    float4 bounce;
    BounceGuide guide;
};

bool finiteBounce(BounceSample sample)
{
    return all(isfinite(sample.sky)) && all(isfinite(sample.bounce))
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
                   float3 point, float plane, bool use_depth)
{
    if (sample.object == 0u || sample.object != object) return 0.0;
    // At a grazing angle adjacent pixels on the same plane can have a large
    // difference in range. The plane test still excludes a step in the surface.
    float depth = use_depth ? abs(sample.distance - distance) / max(0.10, 0.025 * distance) : 0.0;
    float aligned = 1.0;
    if (sample.normal != packed)
    {
        float3 neighbour = unpack_normal(sample.normal);
        aligned = smoothstep(0.90, 0.98, dot(neighbour, normal));
        plane = dot(neighbour, point);
    }
    // Reject parallel steps and ledges even when they share an object and face normal.
    float above = abs(sample.plane - plane) / (0.012 + 0.5 * frame.pixel * distance);
    return (1.0 - smoothstep(0.28, 1.0, max(depth, above))) * aligned;
}
