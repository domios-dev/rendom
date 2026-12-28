// Hardware alpha-blended volumetric air ribbon sheets (crest sand plumes, ground sand snakes,
// wind-torn mist shreds). Full-resolution sub-pixel wisps with soft depth fade against terrain,
// wind-scrolling tearing noise, traveling gusts, sun shadows, and forward-scattering glow.
#undef FOG_WIND
#include "air_common.slang"
#include "raster_camera.slang"
#include "fast_shadows.slang"
#include "fast_gbuf.slang"

struct AirRibbonSegGpu
{
    float4 p0_s0;    // xyz: world start point along crest/path, w: cumulative arc length s0 (m)
    float4 p1_s1;    // xyz: world end point along crest/path,   w: cumulative arc length s1 (m)
    float4 flow_len; // xyz: fallback downwind direction (or ground width axis), w: downwind length (m)
    uint4  meta;     // x: volume_idx, y: layer_idx, z: layer_count, w: flags (bit 0: ground_snake, bits 1..2: end_cap)
};

ConstantBuffer<FroxelParams> fp;
StructuredBuffer<LookStage> stage;
StructuredBuffer<AirVolumeGpu> volumes;
StructuredBuffer<AirRibbonSegGpu> ribbon_segs;
StructuredBuffer<AirObstacleGpu> air_obstacles;
StructuredBuffer<FastHit> hits;
Texture3D<float4> cloud_shape_tex;
Texture3D<float4> cloud_detail_tex;
SamplerState cloud_wrap_sampler;

static const uint RIBBON_U_SEGS = 12u;

struct VSOut
{
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float4 uv_data   : TEXCOORD2; // x: u (0..1 downwind), y: crest_s (m), z: downwind_dist (m), w: gust (0..1)
    float4 extra     : TEXCOORD3; // x: layer_t (0..1), y: end_fade (0..1), z: len (m), w: kind (0 crest, 1 snake)
    nointerpolation uint vol_idx : TEXCOORD4;
};

float4 projectRibbonWorld(float3 w)
{
    float3 rel = w - cam.eye;
    float d = dot(rel, cam.forward);
    float cx = (dot(rel, cam.right) - cam.shift_x * d) * cam.inv_half_x;
    float cy = -(dot(rel, cam.up) - cam.shift_y * d) * cam.inv_half_y;
    return float4(cx, cy, cam.z_near, d);
}

// Deterministic traveling gust wave in [0, 1] driven by scene wind (pure function of world pos & time).
float ribbon_gust(float3 p, float2 wdir, float2 wperp, float seed_f)
{
    float gust_sz = max(fp.wind_gust.x, 16.0);
    float gust_str = saturate(fp.wind_gust.y);
    float speed = max(length(fp.wind_drift.xy), 3.0);
    // Gust fronts travel slightly faster than mean wind so distinct surges sweep visibly along the ridge!
    float along = dot(p.xy, wdir) - speed * fp.time * 1.35;
    float across = dot(p.xy, wperp) - speed * fp.time * 0.22;
    float3 uvw0 = float3(along / (gust_sz * 1.9), across / (gust_sz * 0.95), fp.time * 0.035 + seed_f);
    float3 uvw1 = float3(along / (gust_sz * 0.85) + 0.37, across / (gust_sz * 0.55) + 0.71, fp.time * 0.06 + seed_f * 1.7);
    float n0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uvw0, 0.0).r;
    float n1 = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, uvw1, 0.0).r;
    // Strong contrast between gust surges (~1.0) and quiet lulls (~0.06) so sand comes in real waves!
    float raw = smoothstep(0.24, 0.78, n0 * 0.65 + n1 * 0.35);
    return lerp(0.55, raw, max(gust_str, 0.45));
}

// Smooth potential-flow lateral bend around standing figures / solid obstacles for ground sand snakes.
float3 ribbon_obstacle_bend(float3 p, float2 wdir, float2 wperp, out float clear_mul)
{
    clear_mul = 1.0;
    uint count = (fp.flags >> 24u) & 0xffu;
    if (count == 0u) return float3(0.0);
    float3 shift = float3(0.0);
    for (uint i = 0u; i < count; ++i)
    {
        AirObstacleGpu ob = air_obstacles[i];
        float r = max(ob.pos_radius.w, 0.45);
        float h = max(ob.vel_height.w, 1.0);
        float dz = p.z - ob.pos_radius.z;
        if (dz < -0.5 || dz > h + 1.2) continue;
        float2 rel = p.xy - ob.pos_radius.xy;
        float along = dot(rel, wdir);
        float across = dot(rel, wperp);
        if (along < -3.0 * r || along > 14.0 * r || abs(across) > 5.0 * r) continue;
        float dist2 = dot(rel, rel);
        float r2 = r * r;
        float z_env = smoothstep(-0.3, 0.15, dz) * (1.0 - smoothstep(h * 0.75, h + 1.0, dz));
        // Push ribbon smoothly around the side of the figure's legs!
        float side = across >= 0.0 ? 1.0 : -1.0;
        float bow = (r2 / max(dist2, r2 * 0.45)) * exp(-abs(along) / (3.2 * r)) * 1.15 * r * z_env;
        shift.xy += wperp * (side * bow);
        // Downwind alternating Karman curl behind the figure!
        if (along > 0.2 * r)
        {
            float w_env = smoothstep(0.2 * r, 1.5 * r, along) * (1.0 - smoothstep(6.0 * r, 14.0 * r, along))
                * exp(-0.5 * pow(across / (r * 1.8), 2.0)) * z_env;
            float speed = max(length(fp.wind_drift.xy), 3.0);
            float phase = along * (1.1 / r) - fp.time * speed * 0.55;
            shift.xy += wperp * (sin(phase) * r * 0.9 * w_env);
            shift.z  += (0.25 + 0.35 * cos(phase)) * r * w_env;
            float pocket = exp(-0.5 * pow(across / (r * 0.7), 2.0))
                * smoothstep(0.1 * r, 0.7 * r, along) * (1.0 - smoothstep(2.0 * r, 5.5 * r, along)) * z_env;
            clear_mul *= (1.0 - 0.75 * pocket);
        }
    }
    return shift;
}

#if RIBBON_STAGE == 0
[shader("vertex")]
VSOut vs_ribbon(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    AirRibbonSegGpu seg = ribbon_segs[iid];
    uint vol_idx = seg.meta.x;
    AirVolumeGpu v = volumes[vol_idx];

    uint quad_i = vid / 6u;
    uint corner = vid % 6u;
    // 2 triangles per downwind quad: (0,0)-(1,0)-(1,1) and (0,0)-(1,1)-(0,1)
    static const float2 CORNERS[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float2 c = CORNERS[corner];
    float u = (float(quad_i) + c.x) / float(RIBBON_U_SEGS);
    float v_seg = c.y;

    float3 base_p = lerp(seg.p0_s0.xyz, seg.p1_s1.xyz, v_seg);
    float crest_s = lerp(seg.p0_s0.w, seg.p1_s1.w, v_seg);
    uint layer_cnt = max(seg.meta.z, 1u);
    float layer_t = (float(seg.meta.y) + 0.5) / float(layer_cnt);
    float layer_signed = (layer_cnt > 1u) ? (float(seg.meta.y) / float(layer_cnt - 1u) * 2.0 - 1.0) : 0.0;
    uint kind = seg.meta.w & 1u;

    // Fade softly at start/end of a finite crest segment span so ribbons never hard-clip at path ends.
    float end_fade = 1.0;
    if ((seg.meta.w & 2u) != 0u) end_fade *= smoothstep(0.0, 1.0, v_seg);
    if ((seg.meta.w & 4u) != 0u) end_fade *= smoothstep(1.0, 0.0, v_seg);

    float2 w2 = fp.wind_drift.xy;
    float wlen = length(w2);
    float2 wdir = wlen > 1e-4 ? (w2 / wlen) : normalize(max(abs(seg.flow_len.xy), float2(1e-4)) * sign(seg.flow_len.xy + 1e-6));
    if (length(wdir) < 0.5) wdir = float2(0.99, 0.14);
    float2 wperp = float2(-wdir.y, wdir.x);
    float speed = max(wlen, 3.0);

    uint seed = v.extra_meta.x & 0x00ffffffu;
    float seed_f = float(seed & 255u) * 0.0137;
    float gust = ribbon_gust(base_p, wdir, wperp, seed_f);

    float rise_k = v.motion_params.y;
    float curl_k = v.motion_params.z;
    float base_len = max(seg.flow_len.w, 1.5);

    float3 world_pos;
    float3 sheet_n;
    float dist_down;

    if (kind == 0u)
    {
        // --- 1. KNIFE-EDGE CREST SAND PLUME SHEETS ---
        // 4 layered sheets skimming off the razor crest lip (starting 0.18m upwind on the sunlit skin),
        // fanning vertically as they lift into the sunrise light and curl downward over the 33-deg slip face!
        float len = base_len * (0.38 + 0.95 * gust);
        dist_down = u * len;

        // Asymmetric fan: bottom layer hugs & cascades down the steep 33-deg slip face;
        // upper layers lift 1.5-3m cleanly above the knife-edge silhouette into the blue sky before curling down!
        float layer_01 = (layer_cnt > 1u) ? (float(seg.meta.y) / float(layer_cnt - 1u)) : 0.5;
        float lift_mul = lerp(0.22, 1.75, layer_01);
        float drop_mul = lerp(1.50, 0.38, layer_01);
        float layer_z = (layer_01 - 0.22) * (0.04 + 1.35 * pow(u, 0.88));
        float lat_spread = layer_signed * 0.20 * u;

        // Parabolic lift right off the knife-edge lip, rolling smoothly over into a curling lee drop!
        float arch_z = rise_k * lift_mul * dist_down * (1.0 - 0.42 * u)
                     - curl_k * drop_mul * 0.30 * dist_down * u * u
                     + layer_z;
        // Subtle travelling wind-flutter ripples moving downwind along each veil!
        float flutter = sin(u * 5.2 - fp.time * speed * 0.92 + crest_s * 0.16 + layer_t * 3.7)
                      * (0.16 * u * sqrt(u) * max(curl_k, 0.2));
        float cross_curl = cos(u * 3.6 - fp.time * speed * 0.68 + crest_s * 0.12 + layer_t * 2.9)
                         * (0.24 * u * u * max(curl_k, 0.2));

        // Start 0.06m slightly upwind & 0.05m above lip so sunlit sand launches seamlessly right off the ridge edge!
        float upwind_skim = -0.06 * (1.0 - u);
        world_pos = base_p
            + float3(wdir.x, wdir.y, 0.0) * (dist_down + upwind_skim)
            + float3(wperp.x, wperp.y, 0.0) * (lat_spread + cross_curl)
            + float3(0.0, 0.0, arch_z + flutter + 0.05);

        float dummy_clear;
        world_pos += ribbon_obstacle_bend(world_pos, wdir, wperp, dummy_clear);

        float3 tangent_v = normalize(seg.p1_s1.xyz - seg.p0_s0.xyz + float3(0.0, 1e-4, 0.0));
        float dz_du = rise_k * lift_mul * (1.0 - 1.1 * u) - curl_k * drop_mul * 0.72 * u;
        float3 tangent_u = normalize(float3(wdir.x, wdir.y, dz_du));
        sheet_n = normalize(cross(tangent_v, tangent_u));
    }
    else
    {
        // --- 2. ANKLE-HIGH GROUND SAND SNAKE SHEETS ---
        // Sinuous ribbons hugging the sunlit windward slope (0.03..0.55 m above sand),
        // slithering laterally with curl waves and bending around standing figures!
        float width_m = max(seg.flow_len.w, 0.45);
        dist_down = crest_s;
        float slither = sin(crest_s * 0.32 - fp.time * speed * 0.55 + layer_t * 6.283) * (0.45 * max(curl_k, 0.3));
        float3 cross_axis;
        if ((seg.meta.y & 1u) == 0u)
        {
            // Ground-hugging horizontal-tilted veil sheet (catches overhead/angled views cleanly!)
            cross_axis = normalize(float3(wperp.x, wperp.y, 0.28));
        }
        else
        {
            // Crossed low vertical fin sheet (gives rich ankle-high thickness from low grazing angles!)
            cross_axis = normalize(float3(wperp.x * 0.25, wperp.y * 0.25, 0.96));
        }
        float offset_u = (u - 0.5) * width_m;
        float base_lift = ((seg.meta.y & 1u) == 0u) ? 0.14 : (width_m * 0.42);
        world_pos = base_p
            + cross_axis * offset_u
            + float3(wperp.x, wperp.y, 0.0) * slither
            + float3(0.0, 0.0, base_lift + 0.08 * gust);

        float dummy_clear;
        world_pos += ribbon_obstacle_bend(world_pos, wdir, wperp, dummy_clear);

        float3 tangent_v = normalize(seg.p1_s1.xyz - seg.p0_s0.xyz + float3(1e-4, 0.0, 0.0));
        sheet_n = normalize(cross(tangent_v, cross_axis));
    }

    o.pos = projectRibbonWorld(world_pos);
    o.world_pos = world_pos;
    o.normal = sheet_n;
    o.uv_data = float4(u, crest_s, dist_down, gust);
    o.extra = float4(layer_t, end_fade, base_len, float(kind));
    o.vol_idx = vol_idx;
    return o;
}
#else
[shader("fragment")]
float4 fs_ribbon(VSOut inp) : SV_Target0
{
    uint2 px = uint2(inp.pos.xy);
    if (any(px >= frame.size)) discard;
    uint at = index_of(px);

    // Exact pixel-level occlusion against the rasterized scene + soft depth fade against sand!
    float scene_d = hits[at].distance;
    float my_d = length(inp.world_pos - cam.eye);
    if (scene_d >= 0.0 && my_d > scene_d + 0.02) discard;

    AirVolumeGpu v = volumes[inp.vol_idx];
    float softness = max(v.shape_params.w, 0.05);
    float fade_m = max(softness * 1.8, 0.18);
    float depth_fade = scene_d < 0.0 ? 1.0 : smoothstep(0.0, fade_m, scene_d - my_d);
    if (depth_fade <= 1e-4) discard;

    float u = inp.uv_data.x;
    float crest_s = inp.uv_data.y;
    float dist_down = inp.uv_data.z;
    float gust = inp.uv_data.w;
    float layer_t = inp.extra.x;
    float end_fade = inp.extra.y;
    float kind = inp.extra.w;

    float2 w2 = fp.wind_drift.xy;
    float wlen = length(w2);
    float2 wdir = wlen > 1e-4 ? (w2 / wlen) : float2(0.99, 0.14);
    float2 wperp = float2(-wdir.y, wdir.x);
    float speed = max(wlen, 3.0) * max(v.motion_params.x, 0.1);

    uint seed = v.extra_meta.x & 0x00ffffffu;
    float3 seed_off = float3(float(seed & 255u), float((seed >> 8u) & 255u), float((seed >> 16u) & 255u)) * 0.037;

    float scale = max(v.shape_params.y, 0.5);
    float detail_amt = saturate(v.shape_params.x);
    float coverage = saturate(v.shape_params.z);
    float curl_k = v.motion_params.z;

    float alpha = 0.0;
    if (kind < 0.5)
    {
        // --- CREST PLUME: SILKY WIND-COMBED FILAMENTS THAT SURGE IN GUSTS & TEAR TO GOSSAMER ---
        // Two independent scrolling octaves at slightly different speeds shear organically with zero contour rings!
        float scroll_a = dist_down - fp.time * speed * (0.95 + 0.22 * layer_t);
        float scroll_b = dist_down - fp.time * speed * (1.32 + 0.18 * layer_t);

        // Gentle smooth cross-wind drift (small amplitude so filaments curve gracefully without marble rings!).
        float3 warp_p = float3(scroll_a / (scale * 4.5), crest_s / (scale * 3.2), layer_t * 1.3 + fp.time * 0.04) + seed_off;
        float gentle_bend = (cloud_shape_tex.SampleLevel(cloud_wrap_sampler, warp_p, 0.0).r - 0.5)
                          * (0.65 * u * max(curl_k, 0.2));

        // 1) Macro wind tongues (10:1 elongated along wind -> distinct separated sand banners peeling off the crest!)
        float3 uv_macro = float3(
            scroll_a / (scale * 4.2),
            (crest_s + gentle_bend * scale) / (scale * 1.15),
            layer_t * 1.9 + fp.time * 0.03
        ) + seed_off;
        float m0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_macro, 0.0).r;
        float m1 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_macro * float3(1.7, 1.9, 1.3) + float3(0.31, 0.67, 0.19), 0.0).g;
        float macro_tongue = saturate(m0 * 0.68 + m1 * 0.32);

        // 2) Fine combed silky wind-streaks (16:1 elongated along wind) + micro-spray whisper!
        float3 uv_fine = float3(
            scroll_b / (scale * 2.3),
            (crest_s + gentle_bend * scale * 0.7) / (scale * 0.22),
            layer_t * 3.1 + u * 0.35
        ) + seed_off * 1.7;
        float f0 = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, uv_fine, 0.0).r;
        float f1 = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, uv_fine * float3(1.8, 3.2, 1.5) + float3(0.41, 0.17, 0.83), 0.0).g;
        float fine_silk = saturate(f0 * 0.58 + f1 * 0.42);

        // Soft feathered tearing (wide transition = ZERO zebra contour lines, pure airy silk!):
        // Near crest: bright sunlit veil; mid-plume: streaming banners; tip: frays into fine wind-ripped threads!
        float banner = smoothstep(lerp(0.16, 0.56, pow(u, 0.82)) * (1.20 - 0.50 * coverage), 0.95, macro_tongue);
        float threads = lerp(0.50, pow(fine_silk, 1.22) * 1.62, detail_amt * (0.55 + 0.45 * u));
        float wispy = saturate(banner * threads);

        // Crisp launch right off the knife-edge lip and gradual gossamer fade downwind
        float root_in = smoothstep(0.0, 0.035, u);
        float tip_out = pow(1.0 - smoothstep(0.18, 1.0, u), 1.30);
        // Strong gust modulation: dramatic golden banners in surges, delicate whispers in lulls!
        float gust_amp = 0.08 + 1.28 * pow(gust, 1.12);
        alpha = wispy * root_in * tip_out * gust_amp * end_fade;
    }
    else
    {
        // --- ANKLE-HIGH GROUND SAND SNAKE ALPHA ---
        float scroll_s = crest_s - fp.time * speed * 1.15;
        float cross_edge = pow(1.0 - smoothstep(0.10, 0.50, abs(u - 0.5)), 1.35);
        float3 uv_snake = float3(
            scroll_s / (scale * 3.2),
            (u * 1.6 + layer_t * 1.9),
            fp.time * 0.05 + layer_t
        ) + seed_off;
        float s0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_snake, 0.0).r;
        float s1 = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, uv_snake * float3(2.0, 2.2, 1.4) + float3(0.23, 0.57, 0.41), 0.0).r;
        float strand = saturate(s0 * lerp(1.0, 0.45 + 0.95 * s1, detail_amt));
        float ribbon = smoothstep(0.25 * (1.2 - 0.5 * coverage), 0.92, strand);
        float obs_clear;
        ribbon_obstacle_bend(inp.world_pos, wdir, wperp, obs_clear);
        alpha = ribbon * cross_edge * (0.12 + 1.25 * pow(gust, 1.1)) * end_fade * obs_clear;
    }

    // Translucent per-layer opacity so 4 overlapping sheets build luminous airy depth while dark slip face shows through!
    float base_op = saturate(v.albedo_dense.w * 0.24);
    alpha = saturate(alpha * base_op * depth_fade);
    if (alpha <= 1e-4) discard;

    // --- SUNLIT FORWARD SCATTERING + REAL HARDWARE SHADOW VISIBILITY ---
    LookStage st = stage[0];
    float3 view_dir = normalize(inp.world_pos - cam.eye);
    float3 sun_dir = way_of(st.key);
    float3 sun_col = st.key.strength > 0.0 ? st.key.colour * st.key.strength : float3(0.0);
    float cos_sun = dot(view_dir, sun_dir);

    // Hardware RayQuery shadow: crest top blazes in direct sunrise; tail curling into 33-deg slip face cools into shadow!
    float sun_vis = 1.0;
    if (st.key.strength > 0.0 && v.vertical_params.w > 0.05)
        sun_vis = traceShadow(inp.world_pos + float3(0.0, 0.0, 0.05), sun_dir, FARTHEST);

    // Physically balanced quartz scatter + bright forward-scatter glow (luminous golden-amber, never clipped white!).
    float fwd_g = clamp(v.scatter_params.y, 0.0, 0.88);
    float back_g = clamp(v.scatter_params.z, -0.6, 0.0);
    float phase = 0.30 + 0.82 * PI * (0.55 * air_dual_hg(cos_sun, fwd_g, back_g, 0.75) + 0.45 * air_hg(cos_sun, 0.35));
    // Luminous golden sunrise rim right where airborne sand launches off the knife-edge lip!
    float rim_glow = 1.0 + 0.75 * exp(-u * 4.5) * v.scatter_params.w;

    float3 sky_env = sky_light(st.sky, float3(0.0, 0.0, 1.0)) * 0.24
                   + sky_light(st.sky, normalize(float3(view_dir.xy, 0.15))) * 0.18;
    // Warm reflected sand bounce from the sunlit dune face below (keeps shadow tail warm dusky terracotta, never grey).
    float3 sand_bounce = v.albedo_dense.rgb * (st.key.colour * (st.key.strength * 0.055));
    float3 lit = sun_col * (sun_vis * phase * rim_glow) + (sky_env + sand_bounce) * v.motion_params.w;

    float3 albedo = saturate(v.albedo_dense.rgb) * (1.0 - saturate(v.scatter_params.x));
    float3 scatter_rgb = albedo * lit;

    float4 out_col = float4(max(scatter_rgb * alpha, 0.0), alpha);
    return all(isfinite(out_col)) ? out_col : float4(0.0);
}
#endif
