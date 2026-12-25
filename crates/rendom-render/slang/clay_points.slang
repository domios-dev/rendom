// Points for clay: each grain is a soft dot in the picture, added where nothing stands before it. A grain smaller than a
// pixel stays visible, because clay is there to show where things are.
import hit;
import piece;

struct Params
{
    float3 eye;
    uint first;
    float3 right;        // to the right edge of the picture, one metre away
    uint count;
    float3 forward;
    float grown;         // times the radius of the table
    float3 up;
    float pixel;         // height of a pixel one metre away
    float3 colour;
    uint unused;
    float2 aside;        // the shift of the camera, in halves of the picture
    uint2 size;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
StructuredBuffer<PointRest> rest;
StructuredBuffer<PointNow> now;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<uint> dots; // three for each pixel, 1024 is 1

[shader("compute")] [numthreads(128, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    uint row = params.first + id.x;
    PointNow point = now[row];
    if (!(point.radius > 0.0)) return;
    float3 way = point.place - params.eye;
    float depth = dot(way, params.forward), far = length(way);
    if (depth < 0.05) return;
    float2 at = float2(dot(way, params.right) / dot(params.right, params.right), dot(way, params.up) / dot(params.up, params.up)) / depth - params.aside;
    float2 place = float2(0.5 + 0.5 * at.x, 0.5 - 0.5 * at.y) * float2(params.size);
    float wide = point.radius * params.grown / (params.pixel * depth), radius = clamp(wide, 0.6, 8.0);
    float strong = clamp(wide * wide, 0.2, 1.0);
    int2 low = int2(floor(place - radius - 0.5)), high = int2(ceil(place + radius + 0.5));
    if (any(high < 0) || any(low >= int2(params.size))) return;
    float3 colour = rest[row].colour * params.colour;
    for (int y = max(low.y, 0); y < min(high.y, int(params.size.y)); y++)
        for (int x = max(low.x, 0); x < min(high.x, int(params.size.x)); x++)
        {
            float share = saturate(radius + 0.5 - distance(float2(x, y) + 0.5, place));
            uint pixel = uint(y) * params.size.x + uint(x);
            float before = hits[pixel].distance;
            if (share <= 0.0 || (before >= 0.0 && before < far)) continue;
            uint3 light = uint3(1024.0 * min(colour * share * strong, 16.0));
            InterlockedAdd(dots[3 * pixel], light.x);
            InterlockedAdd(dots[3 * pixel + 1], light.y);
            InterlockedAdd(dots[3 * pixel + 2], light.z);
        }
}
