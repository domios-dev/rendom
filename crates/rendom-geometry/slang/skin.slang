// Skinning of one skinned mesh instance on the card.
// Matches `rendom_mesh::Skeleton::skin` on CPU:
// - `params.skin_mode == 0u`: exact 4-bone affine LBS + cofactor normals (default for existing files).
// - `params.skin_mode != 0u`: rigid dual-quaternion skinning (Kavan et al.) with automatic LBS fallback.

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
    uint skin_mode;    // 0 = Linear (LBS), 1 = Dual (DQS with rigid fallback)
    uint _pad;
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

bool boneToDualQuat(BoneMatrix b, out float4 qr, out float4 qd)
{
    float3 c0 = float3(b.r0.x, b.r1.x, b.r2.x);
    float3 c1 = float3(b.r0.y, b.r1.y, b.r2.y);
    float3 c2 = float3(b.r0.z, b.r1.z, b.r2.z);
    float det = dot(c0, cross(c1, c2));
    if (abs(dot(c0, c0) - 1.0) > 1e-2 || abs(dot(c1, c1) - 1.0) > 1e-2 || abs(dot(c2, c2) - 1.0) > 1e-2
        || abs(dot(c0, c1)) > 1e-2 || abs(dot(c0, c2)) > 1e-2 || abs(dot(c1, c2)) > 1e-2 || det < 0.98)
    {
        qr = float4(0.0, 0.0, 0.0, 1.0);
        qd = float4(0.0);
        return false;
    }
    float trace = b.r0.x + b.r1.y + b.r2.z;
    if (trace > 0.0)
    {
        float s = sqrt(trace + 1.0) * 2.0;
        qr = float4((b.r2.y - b.r1.z) / s, (b.r0.z - b.r2.x) / s, (b.r1.x - b.r0.y) / s, 0.25 * s);
    }
    else if (b.r0.x > b.r1.y && b.r0.x > b.r2.z)
    {
        float s = sqrt(1.0 + b.r0.x - b.r1.y - b.r2.z) * 2.0;
        qr = float4(0.25 * s, (b.r0.y + b.r1.x) / s, (b.r0.z + b.r2.x) / s, (b.r2.y - b.r1.z) / s);
    }
    else if (b.r1.y > b.r2.z)
    {
        float s = sqrt(1.0 + b.r1.y - b.r0.x - b.r2.z) * 2.0;
        qr = float4((b.r0.y + b.r1.x) / s, 0.25 * s, (b.r1.z + b.r2.y) / s, (b.r0.z - b.r2.x) / s);
    }
    else
    {
        float s = sqrt(1.0 + b.r2.z - b.r0.x - b.r1.y) * 2.0;
        qr = float4((b.r0.z + b.r2.x) / s, (b.r1.z + b.r2.y) / s, 0.25 * s, (b.r1.x - b.r0.y) / s);
    }
    qr *= rsqrt(max(dot(qr, qr), 1e-20));
    float3 t = float3(b.r0.w, b.r1.w, b.r2.w);
    qd = 0.5 * float4(
        t.x * qr.w + t.y * qr.z - t.z * qr.y,
        -t.x * qr.z + t.y * qr.w + t.z * qr.x,
        t.x * qr.y - t.y * qr.x + t.z * qr.w,
        -t.x * qr.x - t.y * qr.y - t.z * qr.z
    );
    return true;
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
        bool did_dqs = false;
        if (params.skin_mode != 0u)
        {
            bool all_rigid = true;
            bool has_first = false;
            float4 q0 = float4(0.0, 0.0, 0.0, 1.0);
            float4 br = float4(0.0);
            float4 bd = float4(0.0);
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
                if (w[k] != 0.0)
                {
                    float4 qr, qd;
                    if (!boneToDualQuat(bones[params.first_bone + j[k]], qr, qd))
                    {
                        all_rigid = false;
                    }
                    else
                    {
                        if (!has_first) { q0 = qr; has_first = true; }
                        float sgn = dot(q0, qr) < 0.0 ? -w[k] : w[k];
                        br += qr * sgn;
                        bd += qd * sgn;
                    }
                }
            }
            if (all_rigid)
            {
                float len2 = dot(br, br);
                if (len2 > 1e-20 && isfinite(len2))
                {
                    float inv = rsqrt(len2);
                    float4 r = br * inv;
                    float4 d = bd * inv;
                    d -= dot(r, d) * r;
                    float3 t = 2.0 * (d.xyz * r.w - r.xyz * d.w + cross(r.xyz, d.xyz));
                    place = p + 2.0 * cross(r.xyz, cross(r.xyz, p) + r.w * p) + t;
                    float3 raw_n = rn + 2.0 * cross(r.xyz, cross(r.xyz, rn) + r.w * rn);
                    float nlen2 = dot(raw_n, raw_n);
                    normal = (nlen2 > 1e-20 && isfinite(nlen2)) ? raw_n * rsqrt(nlen2) : rn;
                    did_dqs = true;
                }
            }
        }
        if (!did_dqs)
        {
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
    }
    // Map engine-space place into normalized mesh box (unclamped so animated limbs never clip).
    float3 u = 2.0 * (place - params.middle) / params.size;
    blas_corners[i] = u;
    uint dst = params.first_out + i;
    mesh_corners[dst] = u;
    mesh_normals[dst] = foldNormal(normal);
}
