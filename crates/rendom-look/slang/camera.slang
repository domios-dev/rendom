// The ray of the camera for each pixel: its own place in the pixel and on the lens for each sample.
#include "look.slang"
#include "tiles.slang"
StructuredBuffer<uint> resting;
StructuredBuffer<Remembered> memory;
RWStructuredBuffer<Ray> rays;
RWStructuredBuffer<Path> paths;
RWStructuredBuffer<float3> light;
RWStructuredBuffer<float> share;
RWStructuredBuffer<float4> veil;

// A place around the middle of the pixel, near ones more often: soft edges, and no steps on bright ones.
float tent(float u) { return u < 0.5 ? sqrt(2.0 * u) - 1.0 : 1.0 - sqrt(2.0 - 2.0 * u); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    float2 u = even(id.xy, PAIR_PIXEL);
    float2 screen = (float2(id.xy) + 0.5 + 0.6 * float2(tent(u.x), tent(u.y))) / float2(frame.size);
    float3 way = frame.middle + frame.right * (2.0 * screen.x - 1.0) + frame.up * (1.0 - 2.0 * screen.y);
    float2 spot = frame.lens * on_disc(even(id.xy, PAIR_LENS));
    float3 lens = normalize(frame.right) * spot.x + normalize(frame.up) * spot.y;
    uint at = index_of(id.xy);
    // no ray, so nothing is done for this pixel in any later pass
    bool rests = resting[tile_at(id.xy, frame.size)] != 0;
    // what is remembered needs no ray either; only the fog still asks where it would go
    bool known = frame.memory == MEMORY_READ && is_kept(memory[at]);
    rays[at] = { frame.eye + lens, rests || known ? 0.0 : FARTHEST, normalize(way * frame.focus - lens), 0.0 };
    paths[at] = { float3(1.0), 0.0, float3(1.0), 0.0 };
    light[at] = float3(0.0);
    share[at] = 0.0;
    veil[at] = float4(0.0, 0.0, 0.0, rests ? NO_SAMPLE : 1.0);
}
