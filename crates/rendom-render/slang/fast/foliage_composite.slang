// Composites HDR instanced foliage onto `mean_image` using exact view-axis depth comparison
// against `hits`, and casts 12-tap IGN-rotated Poisson-disk soft PCF swaying forest shadows
// onto ground/terrain pixels (zero square texel blocks up close, soft penumbra everywhere).
// When `WRITE_STYLE` is enabled (a `film.picture` look is active), also updates `hits`, `shown`,
// `linear_out`, `share_out`, and `air_out` so instanced foliage and its ground shadows appear in
// every painted look (`gouache`, `ink`, `wash`, etc.).
import hit;
#include "foliage_common.slang"
#ifndef WRITE_STYLE
#define WRITE_STYLE 0
#endif
#define FAST_HIT_ONLY 1
#include "fast_gbuf.slang"
#if WRITE_STYLE
struct FastShown
{
    uint2 colour_rough;
    uint2 glow_metal;
    uint normal_oct;
    uint mirror_chalk_lamp;
};
#endif

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
#if WRITE_STYLE
RWStructuredBuffer<FastHit> hits;
RWStructuredBuffer<FastShown> shown;
RWStructuredBuffer<float3> linear_out;
RWStructuredBuffer<float> share_out;
RWStructuredBuffer<float4> air_out;
#else
StructuredBuffer<FastHit> hits;
#endif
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

#if WRITE_STYLE
float3 folCameraRay(int2 px)
{
    float2 uv = (float2(px) + 0.5) / float2(cam.width, cam.height);
    float sx = (uv.x * 2.0 - 1.0 - cam.shift_x) / max(cam.inv_half_x, 1e-6);
    float sy = (1.0 - uv.y * 2.0 - cam.shift_y) / max(cam.inv_half_y, 1e-6);
    return normalize(cam.forward + cam.right * sx + cam.up * sy);
}

float3 folWorldAt(int2 px, float fz, out float hit_dist)
{
    float3 ray = folCameraRay(px);
    float view_d = cam.z_near / max(fz, 1e-7);
    hit_dist = view_d / max(dot(ray, cam.forward), 1e-4);
    return cam.eye + ray * hit_dist;
}

float sampleFoliageShadowQuick(float3 world_p, float3 normal, int2 px)
{
    if (light.shadow_enabled < 0.5) return 1.0;
    float3 p = world_p + normal * (light.shadow_bias * 1.5);
    float4 sc = projectSunShadow(p);
    float2 uv = sc.xy * 0.5 + 0.5;
    if (any(uv <= 0.004) || any(uv >= 0.996)) return 1.0;
    float ang = ignDither(float2(px)) * FOLIAGE_TAU;
    float sn = sin(ang), cs = cos(ang);
    float2 radius = float2(2.2 / 2048.0, 2.2 / 2048.0);
    float vis = 0.0;
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        float2 o = POISSON_12[k * 3u];
        float2 rot = float2(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * radius;
        vis += foliage_shadow.SampleLevel(fol_sampler, uv + rot, 0.0) <= sc.z ? 1.0 : 0.0;
    }
    vis *= 0.25;
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    return lerp(1.0, vis, 1.0 - smoothstep(0.42, 0.495, edge));
}
#endif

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
#if WRITE_STYLE
        float hit_dist;
        float3 world_p = folWorldAt(px, fz, hit_dist);

        // Estimate smooth crown normal from screen-space depth gradient, gently blended with a
        // calm upward/camera-facing dome so needle edges never produce noisy normals.
        float3 base_n = normalize(float3(0.0, 0.0, 0.55) - cam.forward * 0.45 + normalize(light.sun_dir) * 0.25);
        int2 px_r = int2(min(px.x + 1, int(cam.width) - 1), px.y);
        int2 px_u = int2(px.x, max(px.y - 1, 0));
        float fz_r = foliage_depth.Load(int3(px_r, 0));
        float fz_u = foliage_depth.Load(int3(px_u, 0));
        float3 fol_n = base_n;
        if (fz_r > 1e-7 && fz_u > 1e-7)
        {
            float dr, du;
            float3 pr = folWorldAt(px_r, fz_r, dr);
            float3 pu = folWorldAt(px_u, fz_u, du);
            float max_step = max(hit_dist * 0.06, 0.25);
            if (abs(dr - hit_dist) < max_step && abs(du - hit_dist) < max_step)
            {
                float3 gn = cross(pr - world_p, pu - world_p);
                float glen = length(gn);
                if (glen > 1e-5)
                {
                    gn /= glen;
                    if (dot(gn, -cam.forward) < 0.0) gn = -gn;
                    fol_n = normalize(lerp(base_n, gn, 0.48));
                }
            }
        }

        float fol_vis = sampleFoliageShadowQuick(world_p, fol_n, px);
        float3 sun = normalize(light.sun_dir);
        float wrap_nl = saturate((dot(fol_n, sun) + 0.35) / 1.35);
        float up_fac = saturate(fol_n.z * 0.5 + 0.5);
        float3 sky = lerp(light.sky_horizon * 0.45, lerp(light.sky_horizon, light.sky_zenith, up_fac), up_fac);
        float3 irr = max(light.sun_colour * (light.sun_strength * 0.78 * wrap_nl * fol_vis) + sky * light.sky_strength, float3(0.14));

        // Undo exponential foliage fog before estimating albedo so painted foliage retains true hue.
        float3 unlit_fc = max(fc.rgb, float3(0.0));
        float exp_fog_t = 0.0;
        if (light.fog_density > 1e-6 && hit_dist > light.fog_start)
        {
            exp_fog_t = saturate(1.0 - exp(-(hit_dist - light.fog_start) * light.fog_density));
            unlit_fc = max((unlit_fc - light.fog_colour * exp_fog_t) / max(1.0 - exp_fog_t, 0.08), float3(0.0));
        }
        float3 fol_albedo = clamp(unlit_fc / irr, float3(0.015), float3(0.92));

        uint oct_n = fastPackOct16(fol_n);
        FastHit out_h;
        out_h.place = world_p;
        out_h.distance = hit_dist;
        out_h.normal_oct = oct_n;
        out_h.object = 0x7fff0001u;
        out_h.row = 0xffffffffu; // NO_PIECE -> world-locked home == place
        out_h.colour_packed = 0u;
        hits[at] = out_h;

        FastShown out_s;
        out_s.colour_rough = fastPackHalf4(float4(fol_albedo, 0.90));
        out_s.glow_metal = fastPackHalf4(float4(0.0, 0.0, 0.0, 0.0));
        out_s.normal_oct = oct_n;
        out_s.mirror_chalk_lamp = 0u;
        shown[at] = out_s;

        linear_out[at] = fc.rgb;
        share_out[at] = fol_vis;

        // Keep volumetric valley fog on trees standing IN the hollow while preventing background
        // valley fog behind a near tree from painting over a foreground spruce!
        if (fh.distance >= 0.0)
        {
            float4 bg_air = air_out[at];
            float ratio = saturate(hit_dist / max(fh.distance, 1.0));
            float trans = lerp(1.0, bg_air.a, ratio);
            air_out[at] = float4(bg_air.rgb * ratio, trans);
        }
        else
        {
            air_out[at] = float4(light.fog_colour * exp_fog_t, 1.0 - exp_fog_t);
        }
#endif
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
#if WRITE_STYLE
                    linear_out[at] = linear_out[at] * shade;
                    share_out[at] = share_out[at] * vis;
#endif
                }
            }
        }
    }
}
