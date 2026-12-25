// Which parts of the picture take the samples after the first ones. Every round still draws as many pixels as the
// picture has, but a noisy tile takes several samples in a round and a calm one none. So nothing idles, a frame costs
// about the same whatever it shows, and its error is smaller. The plan comes from the first samples of this frame
// alone, so a frame drawn by itself is the same as in a film.
//
// The shares follow the noise: for a given number of samples the error of the whole picture is smallest when each tile
// has samples in proportion to its noise (Neyman, "On the Two Different Aspects of the Representative Method", 1934).
#include "tiles.slang"
struct Plan { uint2 size; uint2 tile; uint first; uint rounds; uint round; float focus; };
ConstantBuffer<Plan> plan;

static const uint BINS = 256;           // of the noise, 16 for each doubling, from 1/256 of a step of 255
static const uint PARTS = 64;           // of a sample: whole numbers add up exactly in any order
float noise_of(uint bin) { return exp2(float(bin) / 16.0 - 8.0); }
// How many more samples a tile with this noise wants, in PARTS. `k`: samples for each unit of noise.
uint wish(float noise, float k)
{
    float most = float(4 * plan.rounds);
    return uint(clamp(k * noise - float(plan.first), 0.0, most) * float(PARTS));
}

#if NOISE
// How much noise the eye would see in each tile, from one sample.
#include "rendom/shading/post.slang"
StructuredBuffer<float2> moments;
StructuredBuffer<Post> post;
RWStructuredBuffer<float> noise;

// Grain in the dark disturbs more than the same grain in a bright reflection; with this number no dark place has more
// of it than with samples spread evenly.
static const float DARK_COUNTS = 1.6;

float shown(float bright) { return encode(tone_curve(float3(max(bright, 0.0)), post[0])).g; }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    float all = 0.0, bright = 0.0, n = float(plan.first);
    for (uint y = 0; y < plan.tile.y; y++)
        for (uint x = 0; x < plan.tile.x; x++)
        {
            uint2 p = id.xy * plan.tile + uint2(x, y);
            float2 s = moments[p.y * plan.size.x + p.x] / n;
            float error = sqrt(max(s.y - s.x * s.x, 0.0) / (n - 1.0));
            // on the screen: a step in the dark is seen much more than the same step in the light
            float seen = 0.5 * (shown(s.x + error) - shown(s.x - error));
            all += seen * seen;
            bright += shown(s.x);
        }
    float pixels = float(plan.tile.x * plan.tile.y);
    noise[id.y * tiles.x + id.x] = sqrt(all / pixels * n) * 255.0 * lerp(DARK_COUNTS, 1.0, smoothstep(0.08, 0.3, bright / pixels));
}
#endif

#if AROUND
StructuredBuffer<float> noise;
RWStructuredBuffer<float> wanted;
RWStructuredBuffer<uint> bins;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    // the tiles around it count as well: a thin thing or a moving stone may have been missed here so far
    float most = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = clamp(int2(id.xy) + int2(x, y), int2(0), int2(tiles) - 1);
            most = max(most, (x == 0 && y == 0 ? 1.0 : 0.5) * noise[p.y * tiles.x + p.x]);
        }
    uint bin = uint(clamp((log2(max(most, 1e-6)) + 8.0) * 16.0, 0.0, float(BINS - 1)));
    // `focus` 0: all alike
    wanted[id.y * tiles.x + id.x] = pow(noise_of(bin), plan.focus);
    InterlockedAdd(bins[bin], 1);
}
#endif

#if SOLVE
// How many samples for each unit of noise use up all rounds.
StructuredBuffer<uint> bins;
RWStructuredBuffer<float> scale;

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    uint own[BINS];
    float value[BINS];
    uint tiles = 0;
    for (uint i = 0; i < BINS; i++) { own[i] = bins[i]; value[i] = pow(noise_of(i), plan.focus); tiles += own[i]; }
    float low = 0.0, high = 1e8;
    for (uint turn = 0; turn < 48; turn++)
    {
        float k = 0.5 * (low + high), sum = 0.0;
        for (uint i = 0; i < BINS; i++) if (own[i] != 0) sum += float(own[i]) * float(wish(value[i], k)) / float(PARTS);
        if (sum < float(tiles) * float(plan.rounds)) low = k; else high = k;
    }
    scale[0] = high;
}
#endif

#if ROWS
// The wishes of each row of tiles.
StructuredBuffer<float> wanted;
StructuredBuffer<float> scale;
RWStructuredBuffer<uint> rows;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (id.x >= tiles.y) return;
    uint sum = 0;
    for (uint x = 0; x < tiles.x; x++) sum += wish(wanted[id.x * tiles.x + x], scale[0]);
    rows[id.x] = sum;
}
#endif

#if BEFORE
// The wishes of all rows before each row; the last number is the sum of all.
StructuredBuffer<uint> rows;
RWStructuredBuffer<uint> rows_before;

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    uint count = plan.size.y / plan.tile.y, sum = 0;
    for (uint y = 0; y < count; y++) { rows_before[y] = sum; sum += rows[y]; }
    rows_before[count] = sum;
}
#endif

#if STARTS
// The first place of each tile in the line of all samples still to be taken.
StructuredBuffer<float> wanted;
StructuredBuffer<float> scale;
StructuredBuffer<uint> rows_before;
RWStructuredBuffer<uint> starts;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (id.x >= tiles.y) return;
    uint line = tiles.x * tiles.y * plan.rounds, all = rows_before[tiles.y], sum = rows_before[id.x];
    float share = float(line) / float(max(all, 1));
    for (uint x = 0; x < tiles.x; x++)
    {
        uint i = id.x * tiles.x + x;
        starts[i] = min(uint(float(sum) * share), line);
        sum += wish(wanted[i], scale[0]);
    }
    if (id.x == tiles.y - 1) starts[tiles.x * tiles.y] = line;
}
#endif

#if SLOTS
// Which tile and which of its samples each place of this round draws. Neighbours in the line go to different rounds,
// so the samples of a tile lie at different moments of the open shutter.
StructuredBuffer<uint> starts;
RWStructuredBuffer<uint2> slots;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 tiles = plan.size / plan.tile;
    if (any(id.xy >= tiles)) return;
    uint slot = id.y * tiles.x + id.x, at = slot * plan.rounds + plan.round;
    // the last tile that starts at or before this place
    uint low = 0, high = tiles.x * tiles.y;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        if (starts[middle] <= at) low = middle; else high = middle;
    }
    slots[slot] = uint2(low, plan.first + at - starts[low]);
}
#endif
