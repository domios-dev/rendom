// Linear-blend skinning of one skinned mesh instance on the card.
// Matches `rendom_mesh::Skeleton::skin` on CPU: 4-bone affine blend for positions and cofactor of the blended 3x3
// for normals (exact under non-uniform scale and reflection).

struct BoneMatrix
{
    float4 r0;
    float4 r1;
    float4 r2;
};

struct SkinWeight
{
    uint4 joints;
    float4 weights;
};

struct SkinParams
{
    float3 middle;     // mesh.middle() in engine units
    uint count;        // corners of this mesh
    float3 size;       // size(mesh) in engine units
    uint first_rest;   // start of this mesh's bind-pose data in shared rest buffers
    uint first_out;    // start of this actor's posed slice in mesh_corners / mesh_normals
    uint first_bone;   // start of this actor's bones in `bones`
    uint2 _pad;
};
[[vk::push_constant]] ConstantBuffer<SkinParams> params;

StructuredBuffer<float3> rest_places;
StructuredBuffer<float3> rest_normals;
StructuredBuffer<SkinWeight> skin_weights;
StructuredBuffer<BoneMatrix> bones;
RWStructuredBuffer<float3> blas_corners;
RWStructuredBuffer<float3> mesh_corners;
RWStructuredBuffer<uint> mesh_normals;

// Matches `fold` in `crates/rendom-geometry/src/meshes.rs`.
uint foldNormal(float3 n)
{
    float sum = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    float3 v = n / sum;
    float2 flat = v.z >= 0.0 ? v.xy : (1.0 - abs(v.yx)) * select(v.xy >= 0.0, float2(1.0), float2(-1.0));
    int2 q = int2(round(flat * 32767.0));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16);
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.count) return;
    uint src = params.first_rest + i;
    SkinWeight sw = skin_weights[src];
    float3 p = rest_places[src];
    float3 rn = rest_normals[src];
    float sum = sw.weights.x + sw.weights.y + sw.weights.z + sw.weights.w;
    float3 place = p;
    float3 normal = rn;
    if (sum > 0.0)
    {
        uint j[4] = { sw.joints.x, sw.joints.y, sw.joints.z, sw.joints.w };
        float w[4] = { sw.weights.x, sw.weights.y, sw.weights.z, sw.weights.w };
        float4 r0 = float4(0.0), r1 = float4(0.0), r2 = float4(0.0);
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            if (w[k] != 0.0)
            {
                BoneMatrix b = bones[params.first_bone + j[k]];
                r0 += b.r0 * w[k];
                r1 += b.r1 * w[k];
                r2 += b.r2 * w[k];
            }
        }
        float4 p4 = float4(p, 1.0);
        place = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
        float3 c0 = cross(r1.xyz, r2.xyz);
        float3 c1 = cross(r2.xyz, r0.xyz);
        float3 c2 = cross(r0.xyz, r1.xyz);
        float sgn = dot(r0.xyz, c0) < 0.0 ? -1.0 : 1.0;
        float3 raw_n = float3(sgn * dot(c0, rn), sgn * dot(c1, rn), sgn * dot(c2, rn));
        float len2 = dot(raw_n, raw_n);
        normal = (len2 > 1e-20 && isfinite(len2)) ? raw_n * rsqrt(len2) : rn;
    }
    // Map engine-space place into normalized mesh box (unclamped so animated limbs never clip).
    float3 u = 2.0 * (place - params.middle) / params.size;
    blas_corners[i] = u;
    uint dst = params.first_out + i;
    mesh_corners[dst] = u;
    mesh_normals[dst] = foldNormal(normal);
}
