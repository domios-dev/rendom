// Adds the light of a hit and turns the ray into its reflection.
#include "stage.slang"
import start;
StructuredBuffer<Paint> paints;
StructuredBuffer<Hit> hits;
StructuredBuffer<uint> free;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<float3> weights;
RWTexture2D<float4> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint i = id.y * params.size.x + id.x;
    float4 before = params.first != 0 && params.sample == 0 ? float4(0.0) : sum[id.xy];
    float3 light = float3(0.0);
    Hit hit = hits[i];
    Ray ray = rays[i], next = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
    if (ray.farthest > 0.0)
    {
        float3 sky = lerp(float3(0.10, 0.12, 0.16), float3(0.03, 0.05, 0.10), saturate(ray.way.z * 2.0));
        if (hit.distance < 0.0) light = weights[i] * sky;
        else
        {
            Paint paint = { 0, 0.0, 0.0, 0.5, float3(0.5), 0.0 };
            for (uint k = 0; k < params.paints; k++) if (paints[k].object == hit.object) paint = paints[k];
            float3 colour = paint.colour * hit.colour;
            if (paint.check > 0.0)
            {
                float3 p = floor((hit.pattern_point + hit.pattern_offset) / paint.check);
                if (fmod(abs(p.x + p.y + p.z), 2.0) >= 1.0) colour *= 0.7;
            }
            if (hit.row != NO_PIECE) colour *= 1.0 + paint.tint * (randomUnit(randomOfElement(hit.seed, 70)) - 0.5);
            float sun = max(0.0, dot(hit.normal, params.sun)) * float(free[i]);
            float3 lit = colour * (sun * float3(2.4, 2.1, 1.7) + float3(0.13, 0.16, 0.22) * (0.65 + 0.35 * hit.normal.z));
            float mirror = params.last != 0 ? 0.0 : paint.mirror;
            light = weights[i] * lit * (1.0 - mirror);
            if (mirror > 0.0)
            {
                float3 way = reflect(ray.way, hit.normal);
                next.from = leaveHit(hit, way);
                next.farthest = 1e4;
                next.way = normalize(way);
                next.travelled = ray.travelled + hit.distance;
                weights[i] *= mirror;
            }
        }
    }
    rays[i] = next;
    sum[id.xy] = before + float4(light, params.first != 0 ? 1.0 : 0.0);
}
