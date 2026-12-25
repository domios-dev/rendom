// Dull faces get light from everywhere around them, and that light changes slowly over a face. So neighbours on the
// same face share it, and a few samples are enough. Only this light is smoothed: the colour of the stone, lamps,
// shadows, edges and mirrors stay as they are. It uses this frame alone, and goes along the face, never over an edge.
struct Soften { uint2 size; uint far; float pixel; float3 eye; float share; };
ConstantBuffer<Soften> soften;
#if !STEP
StructuredBuffer<float3> bounced;     // sum of the light in question, as seen
#endif
StructuredBuffer<float4> tint;        // sum of the colours it falls on; w: samples that met a face

uint at(uint2 p) { return p.y * soften.size.x + p.x; }

#if START
// What arrives, without the colour of the stone.
RWStructuredBuffer<float4> result;
float3 arrives(uint i) { return bounced[i] / max(tint[i].rgb, 1e-6); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= soften.size)) return;
    uint i = at(id.xy);
    result[i] = float4(0.0);
    if (tint[i].w <= 0.0) return;
    // a single bright dot would become a spot: nothing may be brighter than the brightest neighbour
    float3 most = float3(0.0);
    bool alone = true;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = int2(id.xy) + int2(x, y);
            if ((x == 0 && y == 0) || any(p < 0) || any(p >= int2(soften.size))) continue;
            uint j = at(uint2(p));
            if (tint[j].w <= 0.0) continue;
            most = max(most, arrives(j));
            alone = false;
        }
    float3 c = arrives(i);
    result[i] = float4(alone ? c : min(c, most), 1.0);
}
#endif

#if STEP
StructuredBuffer<float3> place_sum;
StructuredBuffer<float3> normal_sum;
StructuredBuffer<float4> from;
RWStructuredBuffer<float4> result;

// Which way the face of a pixel looks. False where its samples look all ways, such as at a tumbling flake: that is no
// face, so it neither gives nor takes.
bool turned(uint i, out float3 normal)
{
    float far = length(normal_sum[i]);
    normal = normal_sum[i] / max(far, 1e-6);
    return far > 0.5 * tint[i].w;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= soften.size)) return;
    uint i = at(id.xy);
    result[i] = from[i];
    float3 normal;
    if (from[i].w <= 0.0 || !turned(i, normal)) return;
    float3 place = place_sum[i] / tint[i].w;
    float wide = 1.5 * float(soften.far) * soften.pixel * length(place - soften.eye) + 0.002;
    static const float near[3] = { 0.375, 0.25, 0.0625 };
    float4 sum = float4(0.0);
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++)
        {
            int2 p = int2(id.xy) + int2(x, y) * int(soften.far);
            if (any(p < 0) || any(p >= int2(soften.size))) continue;
            uint j = at(uint2(p));
            float3 other;
            if (from[j].w <= 0.0 || !turned(j, other)) continue;
            float beside = dot(normal, place_sum[j] / tint[j].w - place) / wide;
            float same = saturate(dot(normal, other));
            same *= same; same *= same; same *= same;
            sum += float4(from[j].rgb, 1.0) * (near[abs(x)] * near[abs(y)] * same * same * exp(-beside * beside));
        }
    result[i] = float4(sum.rgb / max(sum.w, 1e-9), 1.0);
}
#endif

#if END
StructuredBuffer<float4> from;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= soften.size)) return;
    uint i = at(id.xy);
    if (from[i].w > 0.0) sum[i] += (tint[i].rgb * from[i].rgb - bounced[i]) * soften.share;
}
#endif
