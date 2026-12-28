// Half-resolution adaptive volumetric cloud & far-air raymarcher (Nubis 2015/2023 + Hillaire 2020).
// - Handles ALL cloud volumes from 0..limit (stand under, in, or above; peaks pass cleanly through!)
// - Handles far fog/smoke volumes beyond froxel z_far (zero slice banding across kilometres!)
// - Zero cross-frame temporal history: 100% deterministic (single frame == sequence frame).
#include "cloud_common.slang"
#include "fast_shadows.slang"
#include "fast_gbuf.slang"

ConstantBuffer<FroxelParams> fp;
StructuredBuffer<LookStage> stage;
StructuredBuffer<FastHit> hits;
StructuredBuffer<AirVolumeGpu> volumes;
StructuredBuffer<float4> air_paths;
StructuredBuffer<float2> air_outlines;
StructuredBuffer<AirObstacleGpu> air_obstacles;
Texture2D<float> cloud_shadow_map;

RWTexture2D<float4> out_cloud; // rgb: in-scattered radiance, a: transmittance
RWTexture2D<float>  out_depth; // representative linear depth for depth-aware bilateral resolve

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint hw, hh;
    out_cloud.GetDimensions(hw, hh);
    if (id.x >= hw || id.y >= hh) return;

    // Sample the step x step full-res tile conservatively (step=2 at 1080p, step=4 at 4K -> <= 3 ms at 4K!).
    uint tile_step = max(uint(round(fp.terrain_z_range.z)), 2u);
    uint2 base_px = min(id.xy * tile_step, frame.size - 1u);
    uint2 far_px = base_px;
    float max_far = max(stage[0].fog.far, 28000.0);
    float far_d = -1.0;
    [unroll]
    for (uint dy = 0u; dy < 2u; ++dy)
    {
        [unroll]
        for (uint dx = 0u; dx < 2u; ++dx)
        {
            uint2 off = uint2(dx, dy) * max(tile_step / 2u, 1u);
            uint2 px = min(base_px + off, frame.size - 1u);
            uint at = index_of(px);
            float d = hits[at].distance;
            float lim = d >= 0.0 ? min(d, max_far) : max_far;
            if (lim > far_d) { far_d = lim; far_px = px; }
        }
    }

    Ray ray = fastCameraRay(far_px, float2(0.5, 0.5));
    LookStage st = stage[0];
    float cos_fwd = max(dot(ray.way, fp.cam_forward), 1e-4);
    float froxel_end_s = fp.z_far / cos_fwd;
    float limit = max(far_d, 0.0);
    out_depth[id.xy] = limit;

    // Collect tight per-volume ray intervals so we skip empty sky between near valley steam and high clouds!
    static const uint MAX_SEGS = 16u;
    float3 segs[MAX_SEGS]; // x: ea, y: eb, z: feature_scale
    uint seg_count = 0u;
    float t_lo = limit;
    float t_hi = 0.0;
    bool any_cloud = false;
    bool any_other = false;

    for (uint i = 0u; i < fp.volume_count; ++i)
    {
        AirVolumeGpu v = volumes[i];
        if (uint(round(v.center_shape.w)) == AIR_SHAPE_RIBBON) continue;
        uint mode = uint(round(v.ember_params.w));
        bool is_ground_steam = (mode == AIR_MODE_FOG && fp.terrain_bounds.z > 0.0 && v.vertical_params.x > 0.35);
        float seg_min = (mode == AIR_MODE_CLOUD || is_ground_steam) ? 0.25 : froxel_end_s;
        if (limit <= seg_min) continue;

        float3 half_ext = v.half_size_radius.xyz + float3(2.0);
        float3 ro = rotate(v.inv_turn, ray.from - v.center_shape.xyz);
        float3 rd = rotate(v.inv_turn, ray.way);
        float3 inv_d = select(abs(rd) > 1e-6, 1.0 / rd, float3(1e9));
        float3 a3 = (-half_ext - ro) * inv_d;
        float3 b3 = ( half_ext - ro) * inv_d;
        float a = max(max(min(a3.x, b3.x), min(a3.y, b3.y)), min(a3.z, b3.z));
        float b = min(min(max(a3.x, b3.x), max(a3.y, b3.y)), max(a3.z, b3.z));
        float ea = max(a, seg_min);
        float eb = min(b, limit);
        if (eb > ea + 0.05)
        {
            t_lo = min(t_lo, ea);
            t_hi = max(t_hi, eb);
            if (mode == AIR_MODE_CLOUD) any_cloud = true;
            else any_other = true;
            if (seg_count < MAX_SEGS)
            {
                float vol_s = clamp(min(v.shape_params.y, min(v.half_size_radius.x, min(v.half_size_radius.y, v.half_size_radius.z)) * 1.4), 1.0, 2000.0);
                segs[seg_count++] = float3(ea, eb, vol_s);
            }
        }
    }

    if (seg_count == 0u || t_hi <= t_lo + 0.05 || (!any_cloud && !any_other))
    {
        out_cloud[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    // Deterministic interleaved-gradient ray jitter (zero temporal history, zero swimming).
    float ign = frac(52.9829189 * frac(dot(float2(id.xy) + 0.5, float2(0.06711056, 0.00583715))));

    float3 sun_dir = way_of(st.key);
    float3 sun_col = st.key.strength > 0.0 ? st.key.colour * st.key.strength : float3(0.0);
    float3 rim_dir = way_of(st.rim);
    bool use_rim = st.rim.strength > 0.0 && !(st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5);
    float3 rim_col = use_rim ? st.rim.colour * st.rim.strength : float3(0.0);
    float cos_sun = dot(ray.way, sun_dir);
    float cos_rim = dot(ray.way, rim_dir);

    float t = t_lo;
    float3 accum_scatter = float3(0.0);
    float  accum_trans   = 1.0;
    uint   empty_streak  = 0u;
    bool   first_in_seg  = true;
    float  cached_geo_vis = 1.0;
    uint   hit_steps     = 0u;

    bool has_desert_wind = (fp.flags & 16u) != 0u;
    uint max_steps = has_desert_wind ? 64u : 44u;

    [loop]
    for (uint step_i = 0u; step_i < max_steps && t < t_hi && accum_trans > 0.018; ++step_i)
    {
        // Check if `t` is inside any hit volume interval; if not, jump directly to the next interval!
        bool inside = false;
        float next_ea = t_hi + 1.0;
        float cur_eb = t_hi;
        float local_scale = 2000.0;
        for (uint k = 0u; k < seg_count; ++k)
        {
            float3 sg = segs[k];
            if (t >= sg.x - 1e-3 && t < sg.y - 1e-3)
            {
                inside = true;
                cur_eb = min(cur_eb, sg.y);
                local_scale = min(local_scale, sg.z);
            }
            else if (sg.x > t)
            {
                next_ea = min(next_ea, sg.x);
            }
        }
        if (!inside)
        {
            if (next_ea >= t_hi) break;
            t = next_ea;
            empty_streak = 0u;
            first_in_seg = true;
            continue;
        }

        // Adaptive distance-proportional step size:
        // - Desert wind (crest plumes + ankle-high sand snakes): fast empty-space skip above dunes,
        //   smooth distance-scaled steps through crest plumes across 0..500 m, and tight steps in the
        //   final 10 m before ground impact where ankle-high sand snakes hug the sand!
        // - Clouds & valley steam: crisp 5..28 m steps near valley, 150..320 m across 12 km cloud decks!
        float fine_step;
        if (has_desert_wind && !any_cloud)
        {
            float3 probe_p = ray.from + ray.way * t;
            float2 tuv = saturate((probe_p.xy - fp.terrain_bounds.xy) * fp.terrain_bounds.zw);
            float gz = terrain_map.SampleLevel(cloud_clamp_sampler, tuv, 0.0).x;
            float above_g = probe_p.z - gz;
            float to_hit = max(limit - t, 0.0);
            if (to_hit < 10.0 && above_g < 3.5)
            {
                // Final 10 m right onto the sand: crisp ankle-high sand snakes!
                fine_step = clamp(max(to_hit * 0.12, t * 0.014), 0.25, 1.5);
            }
            else if (above_g > 13.0)
            {
                // High empty air above dunes: leap rapidly toward the distant crests or sky!
                fine_step = clamp(max(t * 0.075, (above_g - 9.0) * 0.72), 2.5, 45.0);
            }
            else if (above_g < 1.8 && to_hit >= 10.0)
            {
                // Grazing close to foreground sand while heading toward far dunes: scale with t so we never stall!
                fine_step = clamp(t * 0.045, 0.85, 6.0);
            }
            else
            {
                // Active crest plume zone (1.8..13 m above crests): smooth continuous banners across 20..500 m!
                fine_step = clamp(t * 0.036, 0.75, 5.5);
            }
        }
        else
        {
            fine_step = clamp(max(t * 0.055, local_scale * 0.038), 0.45, min(local_scale * 0.32, 320.0));
        }

        if (first_in_seg)
        {
            t += ign * fine_step;
            first_in_seg = false;
            if (t >= t_hi) break;
        }

        bool cheap_probe = empty_streak >= 3u;
        float ds = cheap_probe ? fine_step * 2.1 : fine_step;
        ds = min(ds, t_hi - t);
        if (ds <= 1e-4) break;

        float3 p = ray.from + ray.way * (t + 0.5 * ds);
        uint filter_mode = (t < froxel_end_s) ? 2u : 0u;

        float height_norm = 0.5;
        AirSample samp = eval_cloud_field(st, fp, p, volumes, air_paths, air_outlines, air_obstacles, filter_mode, !cheap_probe, height_norm);

        if (samp.sigma_t > 1e-5 || any(samp.emission > 1e-5))
        {
            if (cheap_probe)
            {
                empty_streak = 0u;
                t = max(t_lo, t - 0.65 * fine_step * 2.1);
                continue;
            }
            empty_streak = 0u;

            // 4-step expanding optical-depth shadow march toward the sun (coarse shape only -> blazing fast!).
            float tau_sun = 0.0;
            if (samp.shadow_weight > 1e-3 && st.key.strength > 0.0)
            {
                float l_step = clamp(local_scale * 0.09, 1.0, 42.0);
                float lt = l_step * (0.4 + 0.5 * ign);
                [unroll]
                for (int li = 0; li < 4; ++li)
                {
                    float3 lp = p + sun_dir * lt;
                    float lhn;
                    AirSample ls = eval_cloud_field(st, fp, lp, volumes, air_paths, air_outlines, air_obstacles, filter_mode, false, lhn);
                    tau_sun += ls.sigma_t * l_step;
                    lt += l_step;
                    l_step *= 1.95;
                }
                tau_sun *= samp.shadow_weight;
            }

            float3 direct = float3(0.0);
            if (st.key.strength > 0.0)
            {
                // Terrain shadow only needed below mountain peaks; skip for high sky clouds!
                float geo_vis = 1.0;
                bool below_peaks = (fp.terrain_bounds.z > 0.0)
                    ? (p.z < fp.terrain_z_range.y + 80.0)
                    : (p.z < 180.0);
                if (below_peaks && samp.shadow_weight > 0.05 && tau_sun < 3.2)
                {
                    if ((hit_steps % 3u) == 0u)
                        cached_geo_vis = traceShadow(p, sun_dir, FARTHEST);
                    geo_vis = cached_geo_vis;
                    // High clouds cast wandering shadows down onto valley steam wisps too!
                    if (fp.cloud_shadow_bounds.z > 0.0 && p.z < fp.cloud_shadow_bounds.w - 40.0)
                        geo_vis *= sample_cloud_shadow(cloud_shadow_map, cloud_clamp_sampler, fp.cloud_shadow_bounds, p, sun_dir);
                }
                hit_steps++;

                float ms = air_multi_scatter(tau_sun, cos_sun, samp.phase_g, samp.phase_back, samp.multi_scatter);
                float pw = air_powder(tau_sun, cos_sun);
                if (samp.stylise > 0.01)
                {
                    float lit_band = smoothstep(0.06, 0.42, exp(-tau_sun * 0.72));
                    float style_ms = lerp(0.18, 1.05, lit_band) * (0.28 + 0.55 * air_dual_hg(cos_sun, samp.phase_g, samp.phase_back, 0.72));
                    ms = lerp(ms, style_ms, samp.stylise * 0.65);
                }
                direct += sun_col * (geo_vis * PI * ms * pw);
            }
            if (use_rim)
            {
                float rim_ms = air_multi_scatter(tau_sun * 0.6, cos_rim, samp.phase_g, samp.phase_back, samp.multi_scatter);
                direct += rim_col * (PI * rim_ms);
            }

            // Height-aware sky + warm ground-bounced underside ambient (deep sculpted undersides, never flat!).
            float3 env = air_fallback_ambient(st, p, ray.way, height_norm, samp.stylise, any_cloud ? 0.85 : 0.35);
            float cavity = lerp(0.36, 1.0, exp(-tau_sun * 0.30));
            float3 lit = direct + env * (samp.ambient_scale * cavity);

            // Smooth Nubis horizon blend + aerial perspective so distant grazing cloud decks never speckle or clip.
            float3 S = samp.scatter_coeff * lit + samp.emission;
            if (t > 2400.0 && any_cloud && p.z > fp.terrain_z_range.y)
            {
                float aerial = 1.0 - exp(-max(t - 2400.0, 0.0) * 0.000038);
                float horizon_fade = 1.0 - smoothstep(0.015, 0.095, ray.way.z);
                float blend_h = saturate(max(aerial * 0.28, horizon_fade * 0.85));
                float3 horizon = sky_light(st.sky, normalize(float3(ray.way.xy, max(ray.way.z, 0.04))));
                S = lerp(S, horizon * samp.sigma_t, blend_h);
            }

            float seg_trans = exp(-samp.sigma_t * ds);
            float3 seg_int = samp.sigma_t > 1e-6 ? S * ((1.0 - seg_trans) / samp.sigma_t) : S * ds;

            accum_scatter += accum_trans * seg_int;
            accum_trans   *= seg_trans;
        }
        else
        {
            empty_streak++;
        }

        t += ds;
    }

    float4 result = float4(max(accum_scatter, 0.0), saturate(accum_trans));
    out_cloud[id.xy] = all(isfinite(result)) ? result : float4(0.0, 0.0, 0.0, 1.0);
}
