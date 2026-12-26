// The ray of the camera for each pixel: its own place in the pixel and on the lens for each sample.
#include "slots.slang"
StructuredBuffer<Remembered> memory;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float> share;
RWStructuredBuffer<float4> veil;
RWStructuredBuffer<float3> bounced;
RWStructuredBuffer<float4> dull;
RWStructuredBuffer<float4> front;
RWStructuredBuffer<float4> hidden_light;
RWStructuredBuffer<float> shone_light;

// A place around the middle of the pixel, near ones more often: soft edges, and no steps on bright ones.
float tent(float u) { return u < 0.5 ? sqrt(2.0 * u) - 1.0 : 1.0 - sqrt(2.0 - 2.0 * u); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    if (slot_empty(id.xy))
    {
        rays[at] = { float3(0.0), 0.0, float3(0, 0, 1), 0.0 };
        return;
    }
    uint2 pixel = pixel_of(id.xy);
    float2 u = even(pixel, PAIR_PIXEL);
    float2 screen = (float2(pixel) + 0.5 + 0.6 * float2(tent(u.x), tent(u.y))) / float2(frame.size);
    float3 way = frame.middle + frame.right * (2.0 * screen.x - 1.0) + frame.up * (1.0 - 2.0 * screen.y);
    float2 spot = frame.lens * on_disc(even(pixel, PAIR_LENS));
    float3 lens = normalize(frame.right) * spot.x + normalize(frame.up) * spot.y;
    // what is remembered needs no ray, and nothing is done for it in any later pass; only the fog still asks where it would go
    bool known = frame.memory == MEMORY_READ && is_kept(memory[at]);
    rays[at] = { frame.eye + lens, known ? 0.0 : FARTHEST, normalize(way * frame.focus - lens), 0.0 };
    paths[at] = { float3(1.0), 0.0, float3(1.0), 0.0 };
    light[at] = float3(0.0);
    share[at] = 0.0;
    if (frame.softens != 0) { bounced[at] = float3(0.0); dull[at] = float4(0.0); }
    if (frame.calms != 0) front[at] = float4(0.0);
    if (frame.shafts != 0) { hidden_light[at] = float4(0.0); shone_light[at] = 0.0; }
    veil[at] = float4(0.0, 0.0, 0.0, 1.0);
}
