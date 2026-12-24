// Which parts of the picture need more samples. The answer comes from the samples of this frame alone, so a frame drawn
// by itself is the same as in a film. TILE: how much noise the eye would see in each tile; else: tiles that may rest.
#include "rendom/shading/post.slang"
#include "tiles.slang"
struct Rest { uint2 size; uint samples; float noise; };
ConstantBuffer<Rest> rest;

#if TILE
StructuredBuffer<float2> moments;
StructuredBuffer<Post> post;
RWStructuredBuffer<float> noise;

float shown(float bright) { return encode(tone_curve(float3(max(bright, 0.0)), post[0])).g; }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= tiles_of(rest.size))) return;
    float all = 0.0, count = 0.0, n = float(rest.samples);
    for (uint y = 0; y < TILE_SIZE; y++)
        for (uint x = 0; x < TILE_SIZE; x++)
        {
            uint2 p = id.xy * TILE_SIZE + uint2(x, y);
            if (any(p >= rest.size)) continue;
            float2 s = moments[p.y * rest.size.x + p.x] / n;
            float error = sqrt(max(s.y - s.x * s.x, 0.0) / (n - 1.0));
            // on the screen: a step in the dark is seen much more than the same step in the light
            float seen = 0.5 * (shown(s.x + error) - shown(s.x - error));
            all += seen * seen;
            count += 1.0;
        }
    noise[id.y * tiles_of(rest.size).x + id.x] = sqrt(all / max(count, 1.0)) * 255.0;
}
#else
StructuredBuffer<float> noise;
RWStructuredBuffer<uint> resting;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = tiles_of(rest.size);
    if (any(id.xy >= tiles)) return;
    // the tiles around it count as well: a thin thing or a moving stone may have been missed here so far
    float most = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = clamp(int2(id.xy) + int2(x, y), int2(0), int2(tiles) - 1);
            float far = x == 0 && y == 0 ? 1.0 : 0.5;
            most = max(most, far * noise[p.y * tiles.x + p.x]);
        }
    if (most <= rest.noise) resting[id.y * tiles.x + id.x] = 1;
}
#endif
