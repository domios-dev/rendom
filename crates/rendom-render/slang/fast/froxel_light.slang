// Pass 2 of unified froxel air: evaluates sun/moon/rim with hardware RT shadows +
// volumetric self-shadowing + multi-scattering, every active lamp & spot with hardware RT
// shadows (zero light through walls!), sky + shared 3D light grid bounce, and internal embers.
#if USE_LIGHT_GRID
#include "light_grid.slang"
#endif
#include "air_common.slang"
#include "fast_shadows.slang"
#include "sky_probe.slang"

ConstantBuffer<FroxelParams> fp;
StructuredBuffer<LookStage> stage;
StructuredBuffer<AirVolumeGpu> volumes;
StructuredBuffer<float4> air_paths;
StructuredBuffer<float2> air_outlines;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Brief> briefs;
StructuredBuffer<Cluster> clusters;
StructuredBuffer<Spot> spots;

Texture3D<float4> in_media;
Texture3D<float4> in_emit;
Texture3D<float4> in_extra;
Texture2D<float>  cloud_shadow_map;
SamplerState      froxel_sampler;
RWTexture3D<float4> out_light; // rgb: total in-scattered + emitted radiance/m, a: sigma_t

float froxel_cloud_shadow(float3 p, float3 sun_dir)
{
    float4 bounds = fp.cloud_shadow_bounds;
    if (bounds.z <= 0.0) return 1.0;
    float dz = max(bounds.w - p.z, 0.0);
    float2 proj = p.xy + sun_dir.xy * (dz / max(sun_dir.z, 0.12));
    float2 uv = (proj - bounds.xy) * bounds.z;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 1.0;
    float edge = smoothstep(0.0, 0.08, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return lerp(1.0, saturate(cloud_shadow_map.SampleLevel(froxel_sampler, uv, 0.0)), edge);
}

// Short volumetric optical-depth march toward the key light for thick smoke & cloud self-shadowing.
float self_shadow_tau(LookStage st, float3 p, float3 to_light, float shadow_weight)
{
    if (shadow_weight <= 1e-3 || fp.volume_count == 0u) return 0.0;
    float tau = 0.0;
    float step_len = 0.65;
    float t = 0.35;
    for (int s = 0; s < 4; ++s)
    {
        float3 sp = p + to_light * t;
        AirSample samp = eval_all_air(st, fp, sp, to_light * step_len, volumes, air_paths, air_outlines);
        tau += samp.sigma_t * step_len;
        t += step_len;
        step_len *= 1.85;
    }
    return tau * shadow_weight;
}

[shader("compute")]
[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= fp.dims)) return;

    float4 media = in_media.Load(int4(id, 0));
    float4 emit  = in_emit.Load(int4(id, 0));
    float sigma_t = media.a;
    if (sigma_t <= 1e-6 && !any(emit.rgb > 1e-6))
    {
        out_light[id] = float4(0.0);
        return;
    }

    LookStage st = stage[0];
    float4 extra = in_extra.Load(int4(id, 0));
    float3 scatter_coeff = media.rgb;
    float phase_g       = emit.a;
    float phase_back    = extra.x;
    float multi_scatter = extra.y;
    float shadow_weight = extra.z;
    float ambient_scale = extra.w;

    float2 uv = (float2(id.xy) + 0.5) / float2(fp.dims.xy);
    float3 ray_u = froxel_ray_unnorm(uv);
    float3 ray_dir = normalize(ray_u);

    float u0 = id.z == 0u ? 0.0 : (float(id.z) - 0.5) / float(fp.dims.z);
    float u1 = (float(id.z) + 0.5) / float(fp.dims.z);
    float z0 = froxel_u_to_z(fp, u0);
    float z1 = froxel_u_to_z(fp, u1);
    float3 jitter = air_hash3(id, frame.seed.x + 19u);

    // Two stratified depth samples inside the froxel smooth hard shadow boundaries
    // (window mullions, arches, silhouettes) without temporal history or slice banding!
    float3 p0 = frame.eye + ray_u * lerp(z0, z1, 0.25 + 0.5 * jitter.z);
    float3 p1 = frame.eye + ray_u * lerp(z0, z1, 0.25 + 0.5 * frac(jitter.z + 0.5));
    float3 p_mid = frame.eye + ray_u * (0.5 * (z0 + z1));

    float3 total_scatter = float3(0.0);

    // 1. Key & Rim directional lights with hardware RT shadows + self-shadowing + multi-scattering.
    Far far_lights[2] = { st.key, st.rim };
    if (st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5) far_lights[1].strength = 0.0;

    float3 pts[2] = { p0, p1 };
    for (uint li = 0u; li < 2u; ++li)
    {
        Far l = far_lights[li];
        if (l.strength <= 0.0) continue;
        float3 col = far_light(l, p_mid);
        if (!any(col > 1e-6)) continue;
        float3 to_light = way_of(l);

        // 2-tap deterministic RT visibility inside the froxel kills beam staircasing.
        float vis = 0.0;
        for (uint tap = 0u; tap < 2u; ++tap)
            vis += traceShadow(pts[tap], to_light, FARTHEST);
        vis *= 0.5;
        if (li == 0u && vis > 0.0) vis *= froxel_cloud_shadow(p_mid, to_light);
        if (vis <= 0.0) continue;

        float tau_sun = (li == 0u) ? self_shadow_tau(st, p_mid, to_light, shadow_weight) : 0.0;
        float cos_theta = dot(ray_dir, to_light);
        float ms_phase = air_multi_scatter(tau_sun, cos_theta, phase_g, phase_back, multi_scatter);
        float powder = (tau_sun > 0.05) ? air_powder(tau_sun, cos_theta) : 1.0;

        // Match RENDOM's unit convention: far_light is irradiance on a facing white matte surface;
        // multiply by PI so scattering matches diffuse albedo scale naturally.
        total_scatter += col * (vis * PI * ms_phase * powder);
    }

    // 2. Spot lights with cone falloff + hardware RT shadows (crisp beams, zero wall leaks).
    // When FROXEL_SPOT_BEAMS is active, beams are integrated analytically per pixel in froxel_read.slang
    // so narrow cones never bead across coarse froxel depth slices.
#ifndef FROXEL_SPOT_BEAMS
#define FROXEL_SPOT_BEAMS 0
#endif
#if !FROXEL_SPOT_BEAMS
    for (uint si = 0u; si < frame.spots; ++si)
    {
        Spot sp = spots[si];
        if (sp.strength <= 0.0 || sp.beam <= 0.0) continue;
        float3 col = spot_light(sp, p_mid);
        if (!any(col > 1e-5)) continue;
        float3 to_sp = sp.place - p_mid;
        float dist = length(to_sp);
        if (dist < 1e-3) continue;
        float3 dir = to_sp / dist;
        float vis = 0.0;
        for (uint tap = 0u; tap < 2u; ++tap)
        {
            float3 tp = sp.place - pts[tap];
            float td = length(tp);
            vis += traceShadow(pts[tap], tp / td, max(td - sp.size, 1e-3));
        }
        vis *= 0.5;
        if (vis <= 0.0) continue;
        float cos_theta = dot(ray_dir, dir);
        float ph = air_dual_hg(cos_theta, phase_g, phase_back, 0.78);
        total_scatter += col * (vis * sp.beam * PI * ph);
    }
#endif

    // 3. Small lamps & glowing panes with cluster culling + hardware RT shadows!
    // Every lamp checks traceShadow: zero light leaks through walls, and figures cast volumetric shadows!
    if (frame.lamps > 0u)
    {
        uint max_lamps = min(frame.lamps, 64u);
        for (uint c = 0u; c < frame.clusters; ++c)
        {
            Cluster cl = clusters[c];
            if (cl.bright <= 1e-5) continue;
            // Conservative distance cull using cluster brightness.
            float max_reach = cl.reach + sqrt(max(cl.bright, 0.01) * 400.0);
            float3 dc = cl.middle - p_mid;
            if (dot(dc, dc) > max_reach * max_reach) continue;

            uint end_i = min(cl.first + cl.count, max_lamps);
            for (uint i = cl.first; i < end_i; ++i)
            {
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to_l = l.place - p_mid;
                float d2 = dot(to_l, to_l);
                float soft_r2 = max(l.radius * l.radius, 0.04) + 0.06;
                // Quick brightness threshold cull for distant weak lamps.
                if (brightness(l.power) / (PI * (d2 + soft_r2)) < 5e-4) continue;

                float d = sqrt(max(d2, 1e-6));
                float3 dir = to_l / d;
                float side_scale = 1.0;
                if (any(l.across != 0.0))
                {
                    float3 pn = normalize(cross(l.across, l.along));
                    float nd = dot(pn, -dir);
                    if (l.thick < 0.0 && nd <= 0.0) continue;
                    side_scale = abs(nd);
                }

                // 2-tap RT shadow check from the froxel to the lamp!
                float vis = 0.0;
                for (uint tap = 0u; tap < 2u; ++tap)
                {
                    float3 tp = l.place - pts[tap];
                    float td = length(tp);
                    vis += td > l.radius + 1e-3 ? traceShadow(pts[tap], tp / td, max(td - l.radius, 1e-3)) : 1.0;
                }
                vis *= 0.5;
                if (vis <= 0.0) continue;

                float3 irrad = l.power * (side_scale / (PI * (d2 + soft_r2)));
                float cos_theta = dot(ray_dir, dir);
                // Warm multi-scatter halo around lanterns while staying strictly occluded by walls/figures.
                float ph = air_dual_hg(cos_theta, phase_g, phase_back, 0.72) + 0.22 * multi_scatter / (4.0 * PI);
                float local_att = exp(-min(sigma_t * d * 0.22, 1.8));
                total_scatter += irrad * (vis * PI * 1.45 * ph * local_att);
            }
        }
    }

    // 4. Sky light & bounced light from shared 3D light grid + directional fallback.
    LightGridSample lg = sampleLightGridVolume(p_mid, ray_dir, phase_g);
    float3 fallback_env = air_fallback_ambient(st, p_mid, ray_dir, saturate((p_mid.z - st.fog.floor) / max(st.fog.height * 4.0, 8.0)), 0.0, 0.0);
    // Estimate indoor sky occlusion cheaply with 1 upward ray when light grid is not yet bound.
    if (lg.coverage < 0.999)
    {
        float sky_open = 0.25 + 0.75 * traceShadow(p_mid, float3(0.0, 0.0, 1.0), 80.0);
        fallback_env *= sky_open;
    }
    float3 env_light = lerp(fallback_env, lg.irradiance, lg.coverage);
    total_scatter += env_light * ambient_scale;

    float3 result = scatter_coeff * total_scatter + emit.rgb;
    out_light[id] = all(isfinite(result)) ? float4(max(result, 0.0), sigma_t) : float4(0.0);
}
