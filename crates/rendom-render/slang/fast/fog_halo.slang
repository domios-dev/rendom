static const float HALO_SIZES = 4.0;

float fogHalo(Brief l, Fog f, float3 from, float3 way, float limit, bool one_side)
{
    float near = 0.0, far = limit;
    float3 to = l.place - from;
    float t = dot(to, way);
    float d2 = max(dot(to, to) - t * t, 0.0) + 0.3 * l.radius * l.radius;
    if (d2 > HALO_SIZES * HALO_SIZES * f.halo_size * f.halo_size) return 0.0;
    if (any(l.normal != 0.0))
    {
        float h = -dot(l.normal, to), v = dot(l.normal, way);
        if (one_side) { if (h < 0.0) { if (v <= 0.0) return 0.0; near = -h / v; h = 0.0; v = 1.0; } }
        else if (h < 0.0) { h = -h; v = -v; }
        if (h + v * near <= 0.0) return 0.0;
        if (v < 0.0) far = min(far, -h / v);
    }
    if (near >= far) return 0.0;
    float d = sqrt(d2);
    float sum = (atan((far - t) / d) - atan((near - t) / d)) / d;
    float reach = d / f.halo_size;
    return sum * f.halo / (4.0 * PI) * exp(-reach * reach);
}
