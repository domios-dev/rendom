// Composites HDR instanced foliage onto `mean_image` using exact view-axis depth comparison
// against `hits`, and casts 12-tap IGN-rotated Poisson-disk soft PCF swaying forest shadows
// onto ground/terrain pixels (zero square texel blocks up close, soft penumbra everywhere).
import hit;
#include "foliage_common.slang"
#define FAST_HIT_ONLY 1
#include "fast_gbuf.slang"

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
StructuredBuffer<FastHit> hits;
Texture2D<float4> foliage_color;
Texture2D<float> foliage_depth;
Texture2D<float> foliage_shadow;
SamplerState fol_sampler;
RWTexture2D<float4> mean_image;

static const float2 POISSON_12[12] = {
    float2(-0.326212, -0.405810), float2(-0.840144, -0.073580),
    float2(-0.695914,  0.457137), float2(-0.203345,  0.620716),
    float2( 0.962340, -0.194983), float2( 0.473434, -0.480026),
    float2( 0.519456,  0.767022), float2( 0.185461, -0.893124),
    float2( 0.507431,  0.064425), float2( 0.896420,  0.412458),
    float2(-0.321940, -0.932615), float2(-0.791559, -0.597710)
};

float4 projectSunShadow(float3 world_p)
{
    float3 rel = world_p - light.shadow_origin;
    float x = dot(rel, light.shadow_right) * light.shadow_inv_half;
    float y = -dot(rel, light.shadow_up) * light.shadow_inv_half;
    float z = saturate(1.0 - (dot(rel, light.shadow_fwd) + light.shadow_far * 0.5) / max(light.shadow_far, 1.0));
    return float4(x, y, z, 1.0);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= cam.width || id.y >= cam.height) return;
    int2 px = int2(id.xy);
    uint at = id.y * cam.width + id.x;

    FastHit fh = hits[at];
    float scene_d = fh.distance >= 0.0 ? dot(fh.place - cam.eye, cam.forward) : 1e30;
    float fz = foliage_depth.Load(int3(px, 0));
    bool has_fol = fz > 1e-7;
    float fol_d = has_fol ? (cam.z_near / fz) : 1e30;

    if (has_fol && fol_d < scene_d)
    {
        float4 fc = foliage_color.Load(int3(px, 0));
        mean_image[px] = float4(fc.rgb, 1.0);
        return;
    }

    // Cast fine, soft-edged moving bent-forest shadows onto visible ground/rocks/terrain!
    if (fh.distance >= 0.0 && light.shadow_enabled > 0.5 && light.shadow_ground > 0.5)
    {
        float3 normal = fastUnpackOct16(fh.normal_oct);
        float nl = dot(normal, normalize(light.sun_dir));
        if (nl > 0.02)
        {
            float3 p = fh.place + normal * (light.shadow_bias * 1.25);
            float4 sc = projectSunShadow(p);
            float2 uv = sc.xy * 0.5 + 0.5;
            if (all(uv > 0.004) && all(uv < 0.996))
            {
                // Rotate 12-tap Poisson kernel per pixel with Interleaved Gradient Noise for soft penumbra!
                float ang = ignDither(float2(px)) * FOLIAGE_TAU;
                float sn = sin(ang), cs = cos(ang);
                float2 radius = float2(2.6 / 2048.0, 2.6 / 2048.0);
                float vis = 0.0;
                for (uint k = 0u; k < 12u; ++k)
                {
                    float2 o = POISSON_12[k];
                    float2 rot = float2(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * radius;
                    vis += foliage_shadow.SampleLevel(fol_sampler, uv + rot, 0.0) <= sc.z ? 1.0 : 0.0;
                }
                vis /= 12.0;
                // Smoothly fade shadow out near frustum edges so there is never a hard shadow-box seam.
                float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
                float fade = 1.0 - smoothstep(0.42, 0.495, edge);
                vis = lerp(1.0, vis, fade);
                if (vis < 0.995)
                {
                    float4 cur = mean_image[px];
                    float shade = lerp(0.32, 1.0, vis);
                    mean_image[px] = float4(cur.rgb * shade, cur.a);
                }
            }
        }
    }
}
