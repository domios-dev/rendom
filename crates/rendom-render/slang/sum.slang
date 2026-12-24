// Adds the light of one sample; the last one also divides. Samples come in the order 0, 1, 2 ...
struct Params
{
    uint pixels;
    uint sample;
    uint samples;
};

ConstantBuffer<Params> params;
StructuredBuffer<float3> light;
RWStructuredBuffer<float3> sum;

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.pixels) return;
    float3 total = (params.sample == 0 ? float3(0.0) : sum[id.x]) + light[id.x];
    sum[id.x] = params.sample + 1 == params.samples ? total / float(params.samples) : total;
}
