// Places every box as a pure function of film time.
#include "params.slang"
#include "rendom/instance.slang"
RWStructuredBuffer<RayInstance> instances;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.boxes) return;
    uint n = side(), column = i / 4, level = i % 4;
    float2 cell = float2(column % n, column / n) - 0.5 * (n - 1);

    // each box falls, speeds up and stops dead at its own moment
    float landing = 0.4 + 2.6 * random(column, 1) + 0.25 * level;
    float before = max(0.0, landing - params.time);
    float height = 0.45 + level * 0.9 + 9.0 * before * before;
    float a = 0.3 * random(i, 2) + 3.0 * before, c = cos(a), s = sin(a);
    float3 size = float3(0.7 - 0.1 * level, 0.45, 0.7 - 0.1 * level) * (0.8 + 0.2 * random(i, 3));
    place_instance(instances, i, float3(c, 0, s) * size.x, float3(0, size.y, 0),
                   float3(-s, 0, c) * size.z, float3(cell.x * 2.4, height, cell.y * 2.4),
                   params.shape, i, 255, 0, InstanceOpacity::Opaque);
}
