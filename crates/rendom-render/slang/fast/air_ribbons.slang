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

// Sparse intermittent gust/plume emitter along the crest:
// At most ~25-35% of the crest is active at any instant (2-3 separate plumes with wide calm dark slope
// between them), surging and lulling cleanly in time (pure deterministic function of world pos & time).
float ribbon_gust(float3 p, float crest_s, float2 wdir, float2 wperp, float seed_f)
{
    float gust_sz = max(fp.wind_gust.x, 18.0);
    float gust_str = saturate(fp.wind_gust.y);
    float speed = max(length(fp.wind_drift.xy), 3.0);

    // 1) Localized traveling plume cells along the ridge (~36m & ~58m spacing) drifting slowly with wind!
    float s_drift0 = crest_s - fp.time * speed * 0.24;
    float s_drift1 = crest_s + fp.time * speed * 0.11;
    float along = dot(p.xy, wdir) - fp.time * speed * 1.15;
    float3 uvw0 = float3(along / (gust_sz * 2.2), s_drift0 / (gust_sz * 1.55), fp.time * 0.055 + seed_f);
    float3 uvw1 = float3(along / (gust_sz * 1.2) + 0.41, s_drift1 / (gust_sz * 2.4) + 0.19, fp.time * 0.085 + seed_f * 1.7);
    float n0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uvw0, 0.0).r;
    float n1 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uvw1, 0.0).g;
    float cell = n0 * 0.62 + n1 * 0.38;

    // 2) Broad breathing surge/lull wave across the whole ridge so there are real quiet pauses!
    float lull_wave = 0.5 + 0.5 * sin(fp.time * 1.75 + crest_s * 0.032 + seed_f * 19.0);
    float combined = cell * (0.68 + 0.42 * lull_wave);

    // Sharp sparsity threshold: < 0.54 is strictly 0.0 (bare calm dark slope), leaving 2-3 separate plumes!
    float sparse = smoothstep(0.54, 0.84, combined);
    return lerp(smoothstep(0.40, 0.80, cell), sparse, max(gust_str, 0.70));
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
    float gust = ribbon_gust(base_p, crest_s, wdir, wperp, seed_f);

    float rise_k = v.motion_params.y;
    float curl_k = v.motion_params.z;
    float base_len = max(seg.flow_len.w, 1.5);

    float3 world_pos;
    float3 sheet_n;
    float dist_down;
    float out_kind = float(kind);

    if (kind == 0u)
    {
        // --- 1. LIFTED AIRBORNE CREST SAND PLUME SHEETS + SOFT GROUND SHADOW LAYER ---
        // Active plumes stretch downwind in proportion to gust strength; calm stretches collapse cleanly.
        float len = base_len * (0.30 + 0.95 * gust);
        dist_down = u * len;

        if (seg.meta.y == 0u && layer_cnt >= 3u)
        {
            // Layer 0: soft moving shadow cast by the lifted plume onto the shaded 33-deg slip face below!
            out_kind = 2.0;
            float shadow_drop = -0.645 * dist_down + 0.14;
            world_pos = base_p
                + float3(wdir.x, wdir.y, 0.0) * (dist_down + 0.35)
                + float3(0.0, 0.0, shadow_drop);
            sheet_n = normalize(float3(wdir.x * 0.55, wdir.y * 0.55, 0.84));
        }
        else
        {
            // Layers 1..N-1: LIFTED airborne veil leaving the crest almost level along the wind,
            // rising gently into the light, then gently falling and thinning out — dark slope visible underneath!
            float air_idx = (layer_cnt >= 3u) ? float(seg.meta.y - 1u) / max(float(layer_cnt - 2u), 1.0) : 0.5;
            float air_signed = air_idx * 2.0 - 1.0;

            float lift_mul = lerp(0.65, 1.45, air_idx);
            float layer_z = air_signed * (0.04 + 0.48 * sqrt(u));
            float lat_spread = air_signed * 0.28 * u;

            // Level launch off the sunlit crest lip, gentle rise, soft late settling (stays well ABOVE the -0.65 slip face!)
            float arch_z = rise_k * lift_mul * dist_down * (1.0 - 0.52 * u)
                         - curl_k * 0.14 * dist_down * u * u
                         + layer_z;
            // Gentle slow billowing wave along the airborne veil
            float billow_z = sin(u * 3.2 - fp.time * speed * 0.55 + crest_s * 0.09 + layer_t * 3.1)
                           * (0.14 * u * sqrt(u) * max(curl_k, 0.2));
            float cross_drift = cos(u * 2.6 - fp.time * speed * 0.42 + crest_s * 0.08 + layer_t * 2.4)
                              * (0.20 * u * u * max(curl_k, 0.2));

            // Start 0.42m upwind on the sunlit ridge skin at +0.09m so there is ZERO dark hairline at launch!
            float upwind_skim = -0.42 * (1.0 - u);
            world_pos = base_p
                + float3(wdir.x, wdir.y, 0.0) * (dist_down + upwind_skim)
                + float3(wperp.x, wperp.y, 0.0) * (lat_spread + cross_drift)
                + float3(0.0, 0.0, arch_z + billow_z + 0.09);

            float dummy_clear;
            world_pos += ribbon_obstacle_bend(world_pos, wdir, wperp, dummy_clear);

            float3 tangent_v = normalize(seg.p1_s1.xyz - seg.p0_s0.xyz + float3(0.0, 1e-4, 0.0));
            float dz_du = rise_k * lift_mul * (1.0 - 1.04 * u) - curl_k * 0.28 * u;
            float3 tangent_u = normalize(float3(wdir.x, wdir.y, dz_du));
            sheet_n = normalize(cross(tangent_v, tangent_u));
        }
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
    o.extra = float4(layer_t, end_fade, base_len, out_kind);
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

    float u = inp.uv_data.x;
    float crest_s = inp.uv_data.y;
    float dist_down = inp.uv_data.z;
    float gust = inp.uv_data.w;
    float layer_t = inp.extra.x;
    float end_fade = inp.extra.y;
    float kind = inp.extra.w;

    // Sparse plumes: bare calm dark slope everywhere outside active gusts!
    if (gust <= 0.004) discard;

    // Exact pixel-level occlusion against the rasterized scene + soft depth fade against sand!
    float scene_d = hits[at].distance;
    float my_d = length(inp.world_pos - cam.eye);
    if (scene_d >= 0.0 && my_d > scene_d + 0.04) discard;

    // Ground shadow layer ONLY darkens the solid slope below, never the sky!
    if (kind > 1.5 && scene_d < 0.0) discard;

    AirVolumeGpu v = volumes[inp.vol_idx];
    float softness = max(v.shape_params.w, 0.05);
    // Keep launch root crisp across the sunlit ridge lip (no dark hairline gap), soft depth fade further out!
    float fade_m = lerp(0.03, max(softness * 1.6, 0.22), smoothstep(0.0, 0.16, u));
    float depth_fade = scene_d < 0.0 ? 1.0 : smoothstep(0.0, fade_m, scene_d - my_d);
    if (depth_fade <= 1e-4) discard;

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
    float clump_boost = 0.0;

    if (kind < 0.5 || kind > 1.5)
    {
        // --- SOFT BROAD SAND-MIST VEIL (80% broad billowing body + 20% soft fading internal streaks) ---
        float scroll_a = dist_down - fp.time * speed * (0.85 + 0.18 * layer_t);
        float scroll_b = dist_down - fp.time * speed * (1.15 + 0.14 * layer_t);

        // Gentle smooth low-frequency drift
        float3 warp_p = float3(scroll_a / (scale * 5.2), crest_s / (scale * 4.0), layer_t * 1.2 + fp.time * 0.035) + seed_off;
        float gentle_bend = (cloud_shape_tex.SampleLevel(cloud_wrap_sampler, warp_p, 0.0).r - 0.5)
                          * (0.55 * u * max(curl_k, 0.2));

        // 1) Broad soft low-frequency mist body (80% of visual energy — NO hair/fur texture!)
        float3 uv_body = float3(
            scroll_a / (scale * 4.8),
            (crest_s + gentle_bend * scale) / (scale * 2.5),
            layer_t * 1.5 + fp.time * 0.025 + u * 0.20
        ) + seed_off;
        float b0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_body, 0.0).r;
        float b1 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_body * float3(0.55, 0.65, 0.8) + float3(0.27, 0.61, 0.13), 0.0).r;
        // Soften further downwind (u -> 1 blends toward broader smoother octave!)
        float broad_body = lerp(b0 * 0.65 + b1 * 0.35, b1, smoothstep(0.20, 0.85, u) * 0.65);

        // 2) Subtle internal wind streaks (ONLY ~20% modulation, softening out completely as u -> 1!)
        float3 uv_streak = float3(
            scroll_b / (scale * 3.4),
            (crest_s + gentle_bend * scale * 0.7) / (scale * 0.88),
            layer_t * 2.3 + u * 0.25
        ) + seed_off * 1.6;
        float st0 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_streak, 0.0).g;
        float streak_weight = 0.26 * detail_amt * (1.0 - smoothstep(0.10, 0.78, u));
        float veil_field = broad_body * (1.0 - streak_weight + streak_weight * (0.45 + 1.15 * st0));

        // 3) Torn ragged downwind ends (NO flat geometric cut line across the slope!)
        float3 uv_tear = float3(scroll_a / (scale * 6.0) + 0.19, crest_s / (scale * 1.65) + 0.43, layer_t * 2.1 + fp.time * 0.04) + seed_off;
        float tear_n = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_tear, 0.0).r;
        float torn_end = lerp(0.28, 0.86, tear_n);
        float tip_out = 1.0 - smoothstep(torn_end * 0.36, torn_end, u);
        float root_in = smoothstep(0.0, 0.025, u);

        // Soft cloud-like mist envelope that dissolves organically towards the torn end
        float body_lo = lerp(0.24, 0.56, smoothstep(0.0, torn_end, u)) * (1.18 - 0.42 * coverage);
        float mist = smoothstep(body_lo, min(body_lo + 0.46, 0.98), veil_field);

        alpha = mist * root_in * tip_out * pow(gust, 0.95) * end_fade;

        // 4) Ground shadow layer (kind == 2): soft Beer-Lambert darkening on the shaded slope beneath the lifted plume!
        if (kind > 1.5)
        {
            float shadow_a = saturate(alpha * 0.34 * depth_fade * smoothstep(0.04, 0.18, u));
            if (shadow_a <= 1e-4) discard;
            return float4(0.0, 0.0, 0.0, shadow_a);
        }

        // 5) A few sparse sunlit sand clumps / short flying grain streaks near crest, ONLY against dark slope!
        if (scene_d >= 0.0 && u > 0.02 && u < 0.38 && gust > 0.35)
        {
            float scroll_g = dist_down - fp.time * speed * (1.35 + 0.18 * layer_t);
            // Very sparse short dashes (~0.6m long x 0.09m wide) so only a handful of clumps dart off the lip!
            float3 uv_clump = float3(
                scroll_g / 3.4,
                (crest_s + gentle_bend * 1.4) / 0.55,
                layer_t * 6.3 + fp.time * 0.10
            ) + seed_off * 2.3;
            float c0 = cloud_detail_tex.SampleLevel(cloud_wrap_sampler, uv_clump, 0.0).r;
            float c1 = cloud_shape_tex.SampleLevel(cloud_wrap_sampler, uv_clump * float3(1.9, 2.5, 1.4) + float3(0.47, 0.19, 0.63), 0.0).g;
            float clump = smoothstep(0.925, 0.975, c0 * c1 * 1.52);
            float near_crest = smoothstep(0.02, 0.07, u) * (1.0 - smoothstep(0.18, 0.38, u));
            clump_boost = clump * near_crest * gust * end_fade;
        }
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
        alpha = ribbon * cross_edge * pow(gust, 0.95) * end_fade * obs_clear;
    }

    // Luminous broad translucent mist veil (80%+ of visual read) + subtle sparse clumps near crest!
    float base_op = saturate(v.albedo_dense.w * 0.40);
    alpha = saturate((alpha * base_op + clump_boost * 0.32) * depth_fade);
    if (alpha <= 1e-4) discard;

    // --- WARM SUNLIT GOLDEN SAND FORWARD SCATTERING (ZERO PINK AGAINST BLUE SKY!) ---
    LookStage st = stage[0];
    float3 view_dir = normalize(inp.world_pos - cam.eye);
    float3 sun_dir = way_of(st.key);
    float3 raw_sun = st.key.strength > 0.0 ? st.key.colour * st.key.strength : float3(0.0);
    // Keep airborne quartz sand in warm golden-sand tones (prevent deep orange+blue sky -> salmon pink!).
    float sun_luma = max(raw_sun.r, max(raw_sun.g, raw_sun.b));
    float3 sun_col = lerp(raw_sun, float3(1.0, 0.72, 0.36) * sun_luma, 0.45);
    float cos_sun = dot(view_dir, sun_dir);

    // Hardware RayQuery shadow: lift origin slightly at launch (u < 0.2) so ridge vertex never draws a dark seam!
    float sun_vis = 1.0;
    if (st.key.strength > 0.0 && v.vertical_params.w > 0.05)
    {
        float z_bias = lerp(0.32, 0.06, smoothstep(0.0, 0.22, u));
        sun_vis = traceShadow(inp.world_pos + float3(0.0, 0.0, z_bias), sun_dir, FARTHEST);
    }

    float fwd_g = clamp(v.scatter_params.y, 0.0, 0.88);
    float back_g = clamp(v.scatter_params.z, -0.6, 0.0);
    float phase = 0.28 + 0.78 * PI * (0.55 * air_dual_hg(cos_sun, fwd_g, back_g, 0.75) + 0.45 * air_hg(cos_sun, 0.35));
    // Brightest right at the sunlit crest lip where low sunlight punches through the lifting sand, fading downwind!
    float crest_glow = 1.0 + 0.90 * exp(-u * 4.2) * v.scatter_params.w + 0.65 * clump_boost;

    float3 sky_env = sky_light(st.sky, float3(0.0, 0.0, 1.0)) * 0.20
                   + sky_light(st.sky, normalize(float3(view_dir.xy, 0.15))) * 0.14;
    float3 sand_bounce = v.albedo_dense.rgb * (sun_col * 0.05);
    float3 lit = sun_col * (sun_vis * phase * crest_glow) + (sky_env + sand_bounce) * v.motion_params.w;

    float3 albedo = saturate(v.albedo_dense.rgb) * (1.0 - saturate(v.scatter_params.x));
    float3 scatter_rgb = albedo * lit;

    float4 out_col = float4(max(scatter_rgb * alpha, 0.0), alpha);
    return all(isfinite(out_col)) ? out_col : float4(0.0);
}
#endif
