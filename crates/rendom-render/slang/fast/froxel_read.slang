// Hardware-trilinear froxel read + continuous slice-free far-air tail for distances beyond fp.z_far.
// Included by shade.slang ONLY when FROXEL_AIR != 0 (zero overhead / bit-equal for legacy scenes).
#ifndef RENDOM_FROXEL_READ
#define RENDOM_FROXEL_READ

#include "air_common.slang"

ConstantBuffer<FroxelParams> froxel_params;
Texture3D<float4> froxel_scatter;
SamplerState froxel_sampler;
StructuredBuffer<AirVolumeGpu> air_volumes;
StructuredBuffer<float4> air_paths;
StructuredBuffer<float2> air_outlines;

// Applies unified froxel air (0..z_far) + continuous far-air raymarch (z_far..limit)
// so near beams have crisp froxel shadows and kilometre-scale valleys have zero slices.
// Returns float4(in_scatter_rgb, transmittance) for painted styles.
float4 applyFroxelAir(LookStage st, Ray ray, float hit_dist, uint2 pixel, inout float3 colour)
{
    float far_limit = hit_dist >= 0.0 ? hit_dist : max(st.fog.far, 25000.0);
    float cos_fwd = max(dot(ray.way, froxel_params.cam_forward), 1e-4);
    float view_z = far_limit * cos_fwd;

    float2 uv = (float2(pixel) + 0.5) / float2(frame.size);
    float u_depth = froxel_z_to_u(froxel_params, min(view_z, froxel_params.z_far));
    float half_slice = 0.5 / float(froxel_params.dims.z);

    float4 sc;
    if (u_depth <= half_slice)
    {
        float4 s0 = froxel_scatter.SampleLevel(froxel_sampler, float3(uv, half_slice), 0.0);
        float t = saturate(u_depth / max(half_slice, 1e-6));
        sc = float4(s0.rgb * t, lerp(1.0, s0.a, t));
    }
    else
    {
        sc = froxel_scatter.SampleLevel(froxel_sampler, float3(uv, u_depth), 0.0);
    }

    float3 total_scatter = sc.rgb;
    float  total_trans   = saturate(sc.a);

    // Continuous slice-free far-air tail beyond froxel z_far (for mountain valleys & wide cloud decks).
    float s_start = froxel_params.z_far / cos_fwd;
    if (far_limit > s_start + 0.25 && total_trans > 0.002 &&
        (froxel_params.global_fog != 0u || froxel_params.volume_count > 0u))
    {
        float s_end = min(far_limit, max(st.fog.far, 25000.0));
        // Compute tight ray interval [t_lo, t_hi] overlapping any active far volume or fog top.
        float t_lo = s_end;
        float t_hi = s_start;
        if (froxel_params.global_fog != 0u)
        {
            t_lo = s_start;
            t_hi = s_end;
        }
        else
        {
            for (uint vi = 0u; vi < froxel_params.volume_count; ++vi)
            {
                AirVolumeGpu v = air_volumes[vi];
                float3 half_ext = v.half_size_radius.xyz + float3(2.0);
                float3 ro = rotate(v.inv_turn, ray.from - v.center_shape.xyz);
                float3 rd = rotate(v.inv_turn, ray.way);
                float3 inv_d = select(abs(rd) > 1e-6, 1.0 / rd, float3(1e9));
                float3 t0 = (-half_ext - ro) * inv_d;
                float3 t1 = ( half_ext - ro) * inv_d;
                float a = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
                float b = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
                if (b > max(a, s_start) && a < s_end)
                {
                    t_lo = min(t_lo, max(a, s_start));
                    t_hi = max(t_hi, min(b, s_end));
                }
            }
        }
        if (t_hi > t_lo + 0.25)
        {
            // Deterministic per-pixel sub-step phase (zero temporal drift).
            float j = frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715))));
            static const uint FAR_STEPS = 12u;
            float prev_s = t_lo;
            float3 sun_dir = way_of(st.key);
            float3 sun_col = st.key.strength > 0.0 ? st.key.colour * st.key.strength : float3(0.0);
            float cos_sun = dot(ray.way, sun_dir);

            [loop]
            for (uint i = 0u; i < FAR_STEPS && total_trans > 0.002; ++i)
            {
                float a = float(i + 1u) / float(FAR_STEPS);
                float next_s = lerp(t_lo, t_hi, a * (0.4 + 0.6 * a));
                float ds = next_s - prev_s;
                float3 p = ray.from + ray.way * (prev_s + j * ds);

                AirSample samp = eval_all_air(st, froxel_params, p, ray.way * ds, air_volumes, air_paths, air_outlines);
                if (samp.sigma_t > 1e-6 || any(samp.emission > 1e-6))
                {
                    float tau_sun = 0.0;
                    if (samp.shadow_weight > 1e-3 && st.key.strength > 0.0)
                    {
                        float h_step = max(ds * 0.22, 12.0);
                        AirSample s1 = eval_all_air(st, froxel_params, p + sun_dir * h_step, sun_dir * h_step, air_volumes, air_paths, air_outlines);
                        AirSample s2 = eval_all_air(st, froxel_params, p + sun_dir * (h_step * 3.0), sun_dir * (h_step * 2.0), air_volumes, air_paths, air_outlines);
                        tau_sun = (s1.sigma_t * h_step + s2.sigma_t * (h_step * 2.0)) * samp.shadow_weight;
                    }
                    float3 lit = float3(0.0);
                    if (st.key.strength > 0.0)
                    {
                        float vis = traceShadow(p, sun_dir, FARTHEST);
                        float ms = air_multi_scatter(tau_sun, cos_sun, samp.phase_g, samp.phase_back, samp.multi_scatter);
                        float pw = tau_sun > 0.05 ? air_powder(tau_sun, cos_sun) : 1.0;
                        lit += sun_col * (vis * PI * ms * pw);
                    }
                    float3 env = air_fallback_ambient(st, p, ray.way, saturate((p.z - st.fog.floor) / max(st.fog.height * 4.0, 200.0)), samp.stylise, 0.35);
                    lit += env * samp.ambient_scale;

                    float3 S = samp.scatter_coeff * lit + samp.emission;
                    float seg_trans = exp(-samp.sigma_t * ds);
                    float3 seg_int = samp.sigma_t > 1e-6 ? S * ((1.0 - seg_trans) / samp.sigma_t) : S * ds;
                    total_scatter += total_trans * seg_int;
                    total_trans *= seg_trans;
                }
                prev_s = next_s;
            }
        }
    }

    if (all(isfinite(total_scatter)) && isfinite(total_trans))
    {
        colour = total_scatter + total_trans * colour;
        return float4(total_scatter, total_trans);
    }
    return float4(0.0, 0.0, 0.0, 1.0);
}

#endif
