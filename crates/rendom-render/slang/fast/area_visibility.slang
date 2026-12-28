static const uint AREA_KEY = 0xfffffffeu;

struct AreaVisibility
{
    BounceGuide guide;
    float2 lit;
    float2 penumbra;
    float2 near_blocker;
};

uint2 areaGridSize() { return (frame.size + 3u) / 4u; }
uint2 areaPixel(uint2 cell) { return min(cell * 4u + 2u, frame.size - 1u); }

uint areaSlot(uint light)
{
    if (sparams.soft_shadows.x == light) return 0u;
    if (sparams.soft_shadows.y == light) return 1u;
    return NONE;
}

void areaBasis(float3 way, out float3 a, out float3 b)
{
    // Keep the sample frame continuous near the zenith, where frame_of
    // changes its reference axis.
    float k = rcp(max(1.0 + way.z, 1e-5));
    a = float3(1.0 - way.x * way.x * k, -way.x * way.y * k, -way.x);
    b = float3(-way.x * way.y * k, 1.0 - way.y * way.y * k, -way.y);
    if (way.z < -0.99999) frame_of(way, a, b);
}

// Ratio of screen-space step to receiver-plane world step along a screen axis.
// Prevents grazing floors and walls from over-estimating penumbra width in pixels.
float screenForeshorten(float3 normal, float3 view, float3 axis)
{
    float vn = abs(dot(normal, view));
    float an = dot(normal, axis);
    return vn / max(sqrt(vn * vn + an * an), 1e-5);
}

float areaReceiverWeight(BounceGuide guide, Hit h, float3 point, uint packed, float plane)
{
    uint key = receiverKey(h);
    if (guide.object == 0u || guide.object != key) return 0.0;
    float alignment = 1.0;
    float ndot = 1.0;
    if (guide.normal != packed)
    {
        float3 normal = unpack_normal(guide.normal);
        plane = dot(normal, point);
        ndot = dot(normal, h.normal);
        alignment = smoothstep(0.94, 0.995, ndot);
    }
    float separation = abs(guide.plane - plane);
    float sep = length(float2(4.0 * frame.pixel * h.distance, guide.distance - h.distance));
    float curve = sep * (0.003 + 0.5 * sqrt(max(0.0, 1.0 - ndot * ndot)));
    float tolerance = 0.008 + 0.6 * frame.pixel * h.distance + curve;
    return alignment * (1.0 - smoothstep(0.25, 1.0, separation / tolerance));
}

AreaVisibility areaForStore(AreaVisibility sample)
{
    if (all(isfinite(float2(sample.guide.distance, sample.guide.plane)))
        && all(isfinite(sample.lit)) && all(isfinite(sample.penumbra)) && all(isfinite(sample.near_blocker)))
        return sample;
    AreaVisibility empty = {};
    return empty;
}
