// Adds the light of one sample. Samples come in the order 0, 1, 2 ...
struct Add { uint pixels; uint sample; };
ConstantBuffer<Add> add;
StructuredBuffer<float3> light;
StructuredBuffer<float> share;
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float> share_sum;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= add.pixels) return;
    sum[id.x] = (add.sample == 0 ? float3(0.0) : sum[id.x]) + light[id.x];
    share_sum[id.x] = (add.sample == 0 ? 0.0 : share_sum[id.x]) + share[id.x];
}
