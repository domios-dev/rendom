// The fog: how much light it takes, and which light comes out of it.
#ifndef RENDOM_FOG
#define RENDOM_FOG
#include "look.slang"

float fog_top(Fog f) { return max(f.floor + 7.0 * f.height, f.bands > 0.0 ? f.band_high + 2.0 * f.band_thick : -1e9); }

// Density of the dense layer without its patches.
float fog_layer(Fog f, float z) { return f.dense * exp(-max(z - f.floor, 0.0) / f.height); }

// The even part along a ray from its start to t, exactly: haze and the dense layer.
float fog_even(Fog f, float z, float dz, float t)
{
    float k = dz / f.height, e = exp(-clamp((z - f.floor) / f.height, 0.0, 60.0)), x = k * t;
    float sum = abs(x) < 1e-3 ? t * (1.0 - 0.5 * x) : (1.0 - exp(-clamp(x, -60.0, 60.0))) / k;
    return f.haze * t + f.dense * min(e * sum, t);
}

// What the patches and the bands add to the even part at a place; may be below 0.
float fog_uneven(Fog f, float3 p, float time)
{
    float a = radians(f.drift_way);
    float3 q = p - float3(cos(a), sin(a), 0.0) * (f.drift * time);
    float sum = 0.0;
    float layer = fog_layer(f, p.z);
    if (f.patches > 0.0 && layer > 1e-6)
    {
        // seen from the side a patch is a low bank
        float3 u = float3(q.xy, q.z * 3.0) / f.patch_size;
        float n = smooth_noise(u, 901).height + 0.5 * smooth_noise(u * 2.1 + 5.0, 902).height;
        sum += layer * f.patches * clamp(3.2 * n - 0.25, -1.0, 1.5);
    }
    if (f.bands > 0.0)
    {
        float inside = smoothstep(f.band_low - f.band_thick, f.band_low, p.z) * (1.0 - smoothstep(f.band_high, f.band_high + f.band_thick, p.z));
        if (inside > 0.0)
        {
            float3 u = float3(q.xy / f.band_size, q.z / f.band_thick * 0.5);
            sum += f.bands * inside * smoothstep(0.05, 0.45, smooth_noise(u, 911).height + 0.35 * smooth_noise(u * 2.3 + 3.0, 912).height);
        }
    }
    return sum;
}
float fog_density(Fog f, float3 p, float time) { return max(0.0, f.haze + fog_layer(f, p.z) + fog_uneven(f, p, time)); }

// How much more light goes this way than evenly to all sides; `along`: cosine between the light's way and ours.
float fog_phase(Fog f, float along)
{
    float g = f.forward, d = 1.0 + g * g - 2.0 * g * along;
    return (1.0 - g * g) / (d * sqrt(d));
}

// ---- one point in the beam of a spot, seen from the ray
struct BeamPoint { float t; float chance; };      // chance: how often a point is chosen, for each metre; 0: none

BeamPoint beam_point(Spot s, float3 from, float3 way, float limit, float u)
{
    BeamPoint none = { 0.0, 0.0 };
    // where the ray is inside the cone
    float3 axis = spot_axis(s), o = from - s.place;
    float c = cos(radians(0.5 * s.angle)), c2 = c * c;
    float dv = dot(way, axis), ov = dot(o, axis);
    float a = dv * dv - c2, b = dv * ov - c2 * dot(way, o), k = ov * ov - c2 * dot(o, o);
    float root = b * b - a * k;
    float near = 0.0, far = limit;
    if (root < 0.0) { if (a < 0.0) return none; }
    else if (abs(a) > 1e-7)
    {
        root = sqrt(root);
        float t0 = (-b - root) / a, t1 = (-b + root) / a;
        if (t0 > t1) { float x = t0; t0 = t1; t1 = x; }
        if (a < 0.0)
        {
            // between the two, if they lie on the lit side
            if (ov + dv * 0.5 * (t0 + t1) < 0.0) return none;
            near = max(near, t0); far = min(far, t1);
        }
        // the ray runs more along the axis than the cone opens: it leaves or enters once
        else if (dv > 0.0) near = max(near, t1);
        else far = min(far, t0);
    }
    if (near >= far) return none;
    // more points where the lamp is near, and that exactly cancels its falloff (Kulla and Fajardo 2012)
    float middle = -dot(o, way), h = max(length(o + way * middle), 0.05);
    float lo = atan((near - middle) / h), hi = atan((far - middle) / h);
    float x = h * tan(lerp(lo, hi, u));
    BeamPoint p = { clamp(middle + x, near, far), h / max((hi - lo) * (h * h + x * x), 1e-9) };
    return p;
}
#endif
