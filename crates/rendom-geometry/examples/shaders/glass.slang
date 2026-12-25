// Goes on through a pane: counts the borders, dims the light by the way through the glass, and lets the edges shine.
import hit;

struct GlassParams { uint count; uint leg; uint legs; };
[[vk::push_constant]] ConstantBuffer<GlassParams> params;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<float3> through;    // share of light that is left
RWStructuredBuffer<float3> light;
RWStructuredBuffer<uint> borders;      // for each ray and leg the piece, the highest bit set on the way out

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.y * 65535 * 64 + id.x;
    if (i >= params.count) return;
    if (params.leg == 0) { through[i] = float3(1.0); light[i] = float3(0.0); }
    Ray ray = rays[i];
    Hit hit = hits[i];
    bool met = ray.farthest > 0.0 && hit.distance >= 0.0;
    bool out_there = met && leaves(hit, ray.way);
    borders[i * params.legs + params.leg] = met ? hit.piece | (out_there ? 0x80000000u : 0) : 0;
    if (ray.farthest <= 0.0) return;
    if (!met)
    {
        float up = 0.5 + 0.5 * ray.way.z;
        light[i] += through[i] * lerp(float3(0.10, 0.12, 0.17), float3(0.34, 0.45, 0.62), smoothstep(0.35, 0.75, up));
        ray.farthest = 0.0;
    }
    else
    {
        // the colour of a pane holds what a metre of its glass takes
        if (out_there) through[i] *= exp(-hit.colour * hit.distance);
        float3 n = out_there ? -hit.normal : hit.normal;
        float mirror = 0.04 + 0.96 * pow(1.0 - saturate(dot(n, -ray.way)), 5.0);
        float3 way = reflect(ray.way, n);
        float lamp = pow(saturate(dot(way, normalize(float3(-0.45, -0.55, 0.7)))), 60.0) * 14.0 + saturate(way.z) * 0.5 + 0.1;
        light[i] += through[i] * mirror * lamp;
        through[i] *= 1.0 - mirror;
        ray.from = hit.place;
        ray.travelled += hit.distance;
    }
    rays[i] = ray;
}
