// One-time GPU precomputation of tileable 3D cloud noise textures (Nubis 2015 / Hillaire 2020):
//   NOISE_PASS == 0: 128^3 RGBA8 base cloud shape (R: Perlin-Worley, G/B/A: Worley FBM octaves)
//   NOISE_PASS == 1:  32^3 RGBA8 high-frequency detail erosion (R/G/B: Worley octaves, A: curl)
#ifndef NOISE_PASS
#define NOISE_PASS 0
#endif

RWTexture3D<float4> out_noise;

// Deterministic periodic 3D integer hash in [0, 1)^3 for seamless tiling across period `freq`.
float3 hash3_periodic(int3 p, int freq)
{
    int3 q = ((p % freq) + freq) % freq;
    uint h = uint(q.x) * 374761393u + uint(q.y) * 668265263u + uint(q.z) * 2147483647u + uint(freq) * 1274126177u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    uint hx = h ^ (h >> 16u);
    uint hy = ((h + 0x9e3779b9u) ^ ((h + 0x9e3779b9u) >> 13u)) * 2246822519u;
    hy = hy ^ (hy >> 16u);
    uint hz = ((h + 0x85ebca6bu) ^ ((h + 0x85ebca6bu) >> 13u)) * 3266489917u;
    hz = hz ^ (hz >> 16u);
    return float3(hx & 0xffffu, hy & 0xffffu, hz & 0xffffu) * (1.0 / 65536.0);
}

// Tileable 3D gradient Perlin noise in [0, 1].
float perlin_periodic(float3 uvw, int freq)
{
    float3 p = uvw * float(freq);
    int3 i0 = int3(floor(p));
    float3 f = p - float3(i0);
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float c000 = dot(hash3_periodic(i0 + int3(0, 0, 0), freq) * 2.0 - 1.0, f - float3(0, 0, 0));
    float c100 = dot(hash3_periodic(i0 + int3(1, 0, 0), freq) * 2.0 - 1.0, f - float3(1, 0, 0));
    float c010 = dot(hash3_periodic(i0 + int3(0, 1, 0), freq) * 2.0 - 1.0, f - float3(0, 1, 0));
    float c110 = dot(hash3_periodic(i0 + int3(1, 1, 0), freq) * 2.0 - 1.0, f - float3(1, 1, 0));
    float c001 = dot(hash3_periodic(i0 + int3(0, 0, 1), freq) * 2.0 - 1.0, f - float3(0, 0, 1));
    float c101 = dot(hash3_periodic(i0 + int3(1, 0, 1), freq) * 2.0 - 1.0, f - float3(1, 0, 1));
    float c011 = dot(hash3_periodic(i0 + int3(0, 1, 1), freq) * 2.0 - 1.0, f - float3(0, 1, 1));
    float c111 = dot(hash3_periodic(i0 + int3(1, 1, 1), freq) * 2.0 - 1.0, f - float3(1, 1, 1));

    float x00 = lerp(c000, c100, u.x);
    float x10 = lerp(c010, c110, u.x);
    float x01 = lerp(c001, c101, u.x);
    float x11 = lerp(c011, c111, u.x);
    float y0  = lerp(x00, x10, u.y);
    float y1  = lerp(x01, x11, u.y);
    return saturate(0.5 + 0.95 * lerp(y0, y1, u.z));
}

// Tileable inverted Worley cellular billow (1 at cell centers -> puffy cumulus lobes).
float worley_periodic(float3 uvw, int freq)
{
    float3 p = uvw * float(freq);
    int3 cell = int3(floor(p));
    float3 f = p - float3(cell);
    float min_d2 = 1e6;
    [unroll]
    for (int dz = -1; dz <= 1; ++dz)
    {
        [unroll]
        for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx)
            {
                int3 nc = cell + int3(dx, dy, dz);
                float3 pt = float3(dx, dy, dz) + hash3_periodic(nc, freq);
                float3 d = pt - f;
                min_d2 = min(min_d2, dot(d, d));
            }
        }
    }
    return saturate(1.0 - min_d2 * 1.35);
}

float remap_clamped(float v, float lo, float hi, float nlo, float nhi)
{
    return clamp(nlo + (v - lo) * (nhi - nlo) / max(hi - lo, 1e-5), min(nlo, nhi), max(nlo, nhi));
}

[shader("compute")]
[numthreads(4, 4, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h, d;
    out_noise.GetDimensions(w, h, d);
    if (id.x >= w || id.y >= h || id.z >= d) return;

    float3 uvw = (float3(id) + 0.5) / float3(w, h, d);

#if NOISE_PASS == 0
    // 128^3 base shape: Perlin-Worley FBM + 3 Worley billow octaves.
    float p_fbm = 0.52 * perlin_periodic(uvw, 4)
                + 0.26 * perlin_periodic(uvw, 8)
                + 0.14 * perlin_periodic(uvw, 16)
                + 0.08 * perlin_periodic(uvw, 32);
    float w0 = worley_periodic(uvw, 4);
    float w1 = worley_periodic(uvw, 8);
    float w2 = worley_periodic(uvw, 16);
    float w3 = worley_periodic(uvw, 32);

    float w_fbm0 = 0.625 * w0 + 0.25 * w1 + 0.125 * w2;
    float w_fbm1 = 0.625 * w1 + 0.25 * w2 + 0.125 * w3;
    float w_fbm2 = 0.70  * w2 + 0.30 * w3;

    // Nubis Perlin-Worley remap: lush rounded billows spanning full [0, 1] range.
    float pw = remap_clamped(p_fbm, (1.0 - w_fbm0) * 0.55, 1.0, 0.0, 1.0);
    pw = lerp(w_fbm0, pw, 0.55);
    out_noise[id] = float4(saturate(pw), saturate(w_fbm0), saturate(w_fbm1), saturate(w_fbm2));
#else
    // 32^3 high-frequency erosion & wispy curl detail.
    float d0 = worley_periodic(uvw, 4);
    float d1 = worley_periodic(uvw, 8);
    float d2 = worley_periodic(uvw, 16);
    float curl = perlin_periodic(uvw, 6) * 0.65 + perlin_periodic(uvw, 12) * 0.35;
    out_noise[id] = float4(saturate(d0), saturate(d1), saturate(d2), saturate(curl));
#endif
}
