// Dull faces get light from everywhere around them, and that light changes slowly over a face. So neighbours on the
// same face share it, and a few samples are enough. Only this light is smoothed: the colour of the stone, lamps,
// shadows, edges and mirrors stay as they are. It uses this frame alone, and goes along the face, never over an edge.
struct Soften { uint2 size; uint far; float pixel; float3 eye; float share; };
ConstantBuffer<Soften> soften;
#if !STEP && !DESPECKLE
StructuredBuffer<float3> bounced;     // sum of the light in question, as seen
#endif
StructuredBuffer<float4> tint;        // sum of the colours it falls on; w: samples that met a face

uint at(uint2 p) { return p.y * soften.size.x + p.x; }

#if STEP || DESPECKLE
StructuredBuffer<float3> place_sum;
StructuredBuffer<float3> normal_sum;

// Which way the face of a pixel looks. False where its samples look all ways, such as at a tumbling flake: that is no
// face, so it neither gives nor takes.
bool turned(uint i, out float3 normal)
{
    float far = length(normal_sum[i]);
    normal = normal_sum[i] / max(far, 1e-6);
    return far > 0.5 * tint[i].w;
}
#endif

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
    // a single bright dot would become a spot: clamp to its brightest neighbour
    float3 most = float3(0.0);
    bool any_near = false;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            int2 p = int2(id.xy) + int2(x, y);
            if ((x == 0 && y == 0) || any(p < 0) || any(p >= int2(soften.size))) continue;
            uint j = at(uint2(p));
            if (tint[j].w <= 0.0) continue;
            most = max(most, arrives(j));
            any_near = true;
        }
    float3 c = arrives(i);
    result[i] = float4(any_near ? min(c, most) : c, 1.0);
}
#endif

#if STEP
StructuredBuffer<float4> from;
RWStructuredBuffer<float4> result;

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
StructuredBuffer<float3> src;
RWStructuredBuffer<float3> dst;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= soften.size)) return;
    uint i = at(id.xy);
    float3 c = src[i];
    if (from[i].w > 0.0) c += (tint[i].rgb * from[i].rgb - bounced[i]) * soften.share;
    dst[i] = max(c, 0.0);
}
#endif

#if DESPECKLE
// Surgical 3x3 same-surface variance-gated outlier clamp:
// mirrors/water/emissives have tint.w == 0 and stay untouched; deterministic features (stone bevels,
// thin poles, rim lines, hard shadows, flat edges) have low CV and stay untouched;
// any remaining isolated high-variance firefly specks (CV >= 0.85) are cleanly clamped.
StructuredBuffer<float3> src;
StructuredBuffer<float2> moments;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= soften.size)) return;
    uint i = at(id.xy);
    float3 own = src[i];
    sum[i] = own;
    float b = max(own.r, max(own.g, own.b));
    float3 normal;
    if (tint[i].w <= 0.0 || b <= 0.0 || !turned(i, normal)) return;
    float n = max(tint[i].w, 1.0);
    float m1 = moments[i].x / n;
    float m2 = moments[i].y / n;
    float cv = sqrt(max(m2 - m1 * m1, 0.0)) / max(m1, 1e-5);
    if (cv < 0.60) return;
    float3 place = place_sum[i] / tint[i].w;
    float3 albedo = tint[i].rgb / tint[i].w;
    float wide = 1.25 * float(soften.far) * soften.pixel * length(place - soften.eye) + 0.004;
    float hi1 = 0.0, hi2 = 0.0;
    uint count = 0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            if (x == 0 && y == 0) continue;
            int2 p = int2(id.xy) + int2(x, y) * int(soften.far);
            if (any(p < 0) || any(p >= int2(soften.size))) continue;
            uint j = at(uint2(p));
            float3 other;
            if (tint[j].w <= 0.0 || !turned(j, other)) continue;
            if (dot(normal, other) < 0.94) continue;
            if (abs(dot(normal, place_sum[j] / tint[j].w - place)) > wide) continue;
            float3 other_albedo = tint[j].rgb / tint[j].w;
            float3 da = abs(other_albedo - albedo);
            float a_lim = 0.20 * max(max(albedo.r, max(albedo.g, albedo.b)), max(other_albedo.r, max(other_albedo.g, other_albedo.b))) + 0.012;
            if (max(da.r, max(da.g, da.b)) > a_lim) continue;
            float3 nc = src[j];
            float nb = max(nc.r, max(nc.g, nc.b));
            if (nb > hi1) { hi2 = hi1; hi1 = nb; }
            else if (nb > hi2) { hi2 = nb; }
            count++;
        }
    if (count < 4) return;
    float ref_b = count >= 6 ? hi2 : hi1;
    float cap = ref_b * 1.20 + 0.002 * tint[i].w;
    if (b > cap)
    {
        float3 clamped = own * (cap / b);
        sum[i] = lerp(own, clamped, soften.share);
    }
}
#endif
