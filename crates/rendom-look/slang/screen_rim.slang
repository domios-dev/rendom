// The inward distance to a visible mesh silhouette, in image pixels.
#ifndef RENDOM_SCREEN_RIM
#define RENDOM_SCREEN_RIM
#include "named.slang"

float3 screenRim(Far rim, Hit h, uint2 pixel, StructuredBuffer<Hit> image_hits)
{
    Named receiver;
    if (frame.objects == 0 || !find(h.object, receiver) || receiver.mesh == 0) return float3(0.0);
    float3 way = way_of(rim);
    float2 toward = float2(dot(way, normalize(frame.right)), -dot(way, normalize(frame.up)));
    if (dot(toward, toward) < 1e-4) return float3(0.0);
    toward = normalize(toward);

    float limit = rim.screen_width + 1.0;
    int reach = int(ceil(limit));
    float coverage = 0.0;
    float3 forward = normalize(frame.middle);
    float depth = dot(h.place - frame.eye, forward);
    float clearance = 1.5 * frame.pixel * depth;
    for (int dy = -reach; dy <= reach; dy++)
    {
        for (int dx = -reach; dx <= reach; dx++)
        {
            int2 p = int2(pixel) + int2(dx, dy);
            float radius2 = float(dx * dx + dy * dy);
            if (radius2 == 0.0 || radius2 >= limit * limit || any(p < 0) || any(p >= int2(frame.size))) continue;
            Hit other = image_hits[uint(p.y) * frame.size.x + uint(p.x)];
            bool background = other.distance < 0.0
                || (other.object != h.object && dot(other.place - frame.eye, forward) > depth + clearance);
            if (!background) continue;

            float side = smoothstep(0.0, 0.4, dot(float2(dx, dy) * rsqrt(radius2), toward));
            // The boundary lies between the foreground and background samples.
            float dist = sqrt(radius2) - 0.5;
            float line = 1.0 - smoothstep(rim.screen_width - 0.5, rim.screen_width + 0.5, dist);
            coverage = max(coverage, side * line);
        }
    }
    return far_light(rim, h.place) * coverage;
}
#endif
