struct FogWindMap
{
    float4 originTime;
    float4 stepGround;
    float4 travelHeight;
};

ConstantBuffer<FogWindMap> fogWindMap;
Texture2D<float4> fogMotion;
SamplerState fogMotionSampler;

float3 fog_wind(float3 p)
{
    static const float SIDE = 24.0, LAYERS = 8.0;
    float3 cell = (p - fogWindMap.originTime.xyz) / fogWindMap.stepGround.xyz;
    float3 weight = saturate(min(cell, float3(SIDE - 1.0, SIDE - 1.0, LAYERS - 1.0) - cell) * 0.5);
    // Below the grid use its bottom layer. Far away, keep the same broad drift.
    float local = weight.x * weight.y * (cell.z < 1.0 ? 1.0 : weight.z);
    float above = max((p.z - fogWindMap.stepGround.w) / fogWindMap.travelHeight.w, 0.01);
    float3 background = float3(fogWindMap.travelHeight.xy, 0.0) * pow(above, fogWindMap.travelHeight.z);
    if (local == 0.0) return background;
    float height = clamp(cell.z, 0.0, LAYERS - 1.0);
    float lo = floor(height), hi = min(lo + 1.0, LAYERS - 1.0);
    float2 xy = (clamp(cell.xy, 0.0, SIDE - 1.0) + 0.5) / SIDE;
    float3 a = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, (xy.y + lo) / LAYERS), 0.0).xyz;
    float3 b = fogMotion.SampleLevel(fogMotionSampler, float2(xy.x, (xy.y + hi) / LAYERS), 0.0).xyz;
    return lerp(background, lerp(a, b, height - lo), local);
}
