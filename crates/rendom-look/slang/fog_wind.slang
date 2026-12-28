struct FogWindMap
{
    float4 originTime;
    float4 stepGround;
    float4 travelHeight;
    float4 groundGrid;
    float4 carrier;
};

ConstantBuffer<FogWindMap> fogWindMap;
Texture2D<float4> fogMotion;
SamplerState fogMotionSampler;

float4 fog_wind_sample(float3 p)
{
    static const float SIDE = 24.0, LAYERS = 8.0;
    float3 cell = (p - fogWindMap.originTime.xyz) / fogWindMap.stepGround.xyz;
    float3 weight = saturate(min(cell, float3(SIDE - 1.0, SIDE - 1.0, LAYERS - 1.0) - cell) * 0.5);
    // Below the grid use its bottom layer. Far away, keep the same broad drift.
    float local = weight.x * weight.y * (cell.z < 1.0 ? 1.0 : weight.z);
    float above = max((p.z - fogWindMap.stepGround.w) / fogWindMap.travelHeight.w, 0.01);
    float3 background = float3(fogWindMap.travelHeight.xy, 0.0) * pow(above, fogWindMap.travelHeight.z);
    if (local == 0.0) return float4(background, 0.0);
    float height = clamp(cell.z, 0.0, LAYERS - 1.0);
    float lo = floor(height), hi = min(lo + 1.0, LAYERS - 1.0);
    float2 xy = (clamp(cell.xy, 0.0, SIDE - 1.0) + 0.5) / SIDE;
    if (fogWindMap.groundGrid.z == 0.0)
    {
        float4 a = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, (xy.y + lo) / LAYERS), 0.0);
        float4 b = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, (xy.y + hi) / LAYERS), 0.0);
        return lerp(float4(background, 0.0), lerp(a, b, height - lo), local);
    }
    // Ground heights occupy the lower rows of the same image. Air samples still
    // use only the 24 x 24 cells at each of its eight layers.
    float2 size = float2(96.0, 288.0);
    float4 a = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, xy.y + lo) * SIDE / size, 0.0);
    float4 b = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, xy.y + hi) * SIDE / size, 0.0);
    return lerp(float4(background, 0.0), lerp(a, b, height - lo), local);
}

float3 fog_wind(float3 p) { return fog_wind_sample(p).xyz; }

// Shared height above the static surface for cold fog and ground effects.
// Return the scene floor outside the selected mesh or inside an atlas gap.
float2 fog_ground_surface(float2 p, float floor)
{
    if (fogWindMap.groundGrid.z == 0.0) return float2(floor, 0.0);
    float2 uv = (p - fogWindMap.groundGrid.xy) / fogWindMap.groundGrid.zw;
    if (any(uv < 0.0) || any(uv > 95.0)) return float2(floor, 0.0);
    float2 surface = fogMotion.SampleLevel(fogMotionSampler,
        (uv + float2(0.5, 192.5)) / float2(96.0, 288.0), 0.0).xw;
    if (fogWindMap.carrier.w > 0.0)
        surface.x = surface.y > 0.0 ? surface.x / surface.y : floor;
    return surface;
}

float fog_ground_height(float2 p, float floor) { return fog_ground_surface(p, floor).x; }

// Four corners of each bilinear terrain cell bound its interpolated height.
// The grid bake keeps those bounds next to the height for ray traversal.
float2 fog_ground_cell_bounds(int2 cell, float floor)
{
    if (fogWindMap.groundGrid.z == 0.0 || any(cell < 0) || any(cell > 94))
        return float2(floor);
    return fogMotion.Load(int3(cell + int2(0, 192), 0)).yz;
}
