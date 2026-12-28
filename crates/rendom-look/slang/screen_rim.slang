// The inward distance to a visible mesh silhouette, in image pixels.
#ifndef RENDOM_SCREEN_RIM
#define RENDOM_SCREEN_RIM
#include "named.slang"

float3 screenRim(Far rim, Hit h, uint2 pixel, StructuredBuffer<Hit> image_hits, uint surface_flags)
{
    Named receiver;
    if (frame.objects == 0 || !find(h.object, receiver) || receiver.mesh == 0) return float3(0.0);
    if (rim.screen_marked >= 0.5 && (surface_flags & RIM_MARKED) == 0u) return float3(0.0);
    float3 way = way_of(rim);
    if (rim.screen_aim > 0.0)
    {
        float3 to_aim = rim.aim - h.place;
        if (dot(to_aim, to_aim) > 1e-6)
            way = lerp(way, normalize(to_aim), rim.screen_aim);
    }
    float2 toward = float2(dot(way, normalize(frame.right)), -dot(way, normalize(frame.up)));
    if (dot(toward, toward) < 1e-4) return float3(0.0);
    toward = normalize(toward);
    float taper = 1.0;
    if (rim.screen_falloff > 0.0)
    {
        // Use the surface normal as well as the image edge. A thin part can see
        // background in several directions from the same pixel.
        float2 normal = float2(dot(h.normal, normalize(frame.right)), -dot(h.normal, normalize(frame.up)));
        float facing = dot(normal, toward);
        taper = smoothstep(0.1 * rim.screen_falloff, 0.1 + 0.65 * rim.screen_falloff, facing);
        if (taper <= 0.0) return float3(0.0);
    }

    float limit = rim.screen_width + 1.0;
    int reach = int(ceil(limit));
    float coverage = 0.0;
    float3 forward = normalize(frame.middle);
    float depth = dot(h.place - frame.eye, forward);
    float clearance = max(rim.screen_depth_gap, 1.5 * frame.pixel * depth);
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

            float side = smoothstep(0.2 * rim.screen_falloff, 0.4 + 0.35 * rim.screen_falloff,
                                    dot(float2(dx, dy) * rsqrt(radius2), toward));
            // The boundary lies between the foreground and background samples.
            float dist = sqrt(radius2) - 0.5;
            float line = 1.0 - smoothstep(rim.screen_width - 0.5, rim.screen_width + 0.5, dist);
            coverage = max(coverage, side * line);
        }
    }
    return far_light(rim, h.place) * (coverage * taper);
}

// Reference irradiance for screen_light modulation from active key, spots, and small lamps.
float screenRimRef(LookStage st, StructuredBuffer<Spot> spots, StructuredBuffer<Lamp> lamps)
{
    float ref = st.key.strength > 0.0 ? brightness(st.key.colour) * st.key.strength : 0.0;
    uint max_spots = min(frame.spots, 32u);
    for (uint i = 0u; i < max_spots; i++)
    {
        if (spots[i].strength > 0.0)
            ref = max(ref, brightness(spots[i].colour) * spots[i].strength);
    }
    uint max_lamps = min(frame.lamps, 32u);
    float lamp_sum = 0.0;
    for (uint i = 0u; i < max_lamps; i++)
    {
        if (any(lamps[i].power > 1e-5))
            lamp_sum += brightness(lamps[i].power);
    }
    if (lamp_sum > 0.0)
        ref = max(ref, lamp_sum / (PI * 7.5));
    return max(ref, 1e-4);
}

// Scales the screen-space rim by the shadowed light arriving at the surface.
// Default screen_light == 0 returns 1.0 identically.
float screenRimScale(Far rim, float rim_arrives, float rim_ref)
{
    if (rim.screen_light <= 0.0) return 1.0;
    float norm = rim_arrives / max(rim_ref, 1e-4);
    float lit = smoothstep(0.09, 0.55, norm);
    return lerp(1.0, lit, rim.screen_light);
}
#endif
