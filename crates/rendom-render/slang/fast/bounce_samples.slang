#include "look.slang"
#include "tiles.slang"

struct BounceSample
{
    float3 colour;
    float distance;
    uint object;
    uint normal;
};

uint2 bounceSize() { return (frame.size + 3u) / 4u; }

float bounceWeight(BounceSample sample, uint object, float distance, float3 normal)
{
    if (sample.object == 0u || sample.object != object) return 0.0;
    float depth = abs(sample.distance - distance) / max(0.10, 0.025 * distance);
    return (1.0 - smoothstep(0.28, 1.0, depth)) * smoothstep(0.90, 0.98, dot(unpack_normal(sample.normal), normal));
}
