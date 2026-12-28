module view_wire;

float edgeDistance(float3 a, float3 b, float2 sample_at)
{
    float3 line = cross(a, b);
    return abs(dot(line, float3(sample_at, 1.0))) / max(length(line.xy), 1e-8);
}

// Screen coordinates in homogeneous pixels. Preserve a little mesh tone
// where individual edges become subpixel, and leave the larger edges crisp.
public float wireCoverage(float3 a, float3 b, float3 c, float2 sample_at, float near)
{
    float distance = min(edgeDistance(a, b, sample_at),
                         min(edgeDistance(b, c, sample_at), edgeDistance(c, a, sample_at)));
    float resolved = 1.0;
    if (min(a.z, min(b.z, c.z)) > near)
    {
        float height = min(edgeDistance(a, b, c.xy / c.z),
                           min(edgeDistance(b, c, a.xy / a.z), edgeDistance(c, a, b.xy / b.z)));
        resolved = smoothstep(0.45, 2.6, height);
    }
    float line = 1.0 - smoothstep(0.15, 0.85, distance);
    float dense = 0.10 + 0.23 * line;
    float depth = max(near, (a.z + b.z + c.z) / 3.0);
    float fade = 0.25 + 0.75 * rcp(1.0 + depth * 0.05);
    return lerp(dense, line, resolved) * fade;
}
