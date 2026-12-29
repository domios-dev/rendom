// Hardware-instanced Near & Middle LOD foliage rasterizer (plus directional shadow pass).
// Evaluates hierarchical length-preserving vertex wind + character brushing + mip-coverage-preserving
// alphaMode: MASK cutout + pale-underside + backlit leaf translucency + aerial fog.
#include "foliage_common.slang"
#ifndef SHADOW_PASS
#define SHADOW_PASS 0
#endif
#ifndef WRITE_STYLE
#define WRITE_STYLE 0
#endif
#if !SHADOW_PASS && WRITE_STYLE
#define FAST_HIT_ONLY
#include "fast_gbuf.slang"
#endif

struct MeshDrawPush
{
    uint species_id;
    uint bucket_slot;   // index into visible_lists
    uint is_middle;     // 0 = near (4-level wind), 1 = middle (2-level fast wind)
    uint shadow_pass;   // 0 = camera HDR pass, 1 = directional sun shadow depth pass
    uint corner_offset; // base corner index in shared buffers
    uint mat_cut;       // bit 0: has MASK cutout; bits 1..15: tex_index; bits 16..31: cutoff*65535
    float base_r;
    float base_g;
    float base_b;
    float roughness;
    float translucency;
    uint max_per_bucket;
};
[[vk::push_constant]] ConstantBuffer<MeshDrawPush> dpush;

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
ConstantBuffer<FoliageWind> fw;
StructuredBuffer<FoliageInstance> instances;
StructuredBuffer<FoliageSpeciesInfo> species_info;
StructuredBuffer<VisibleInstance> visible_lists;
StructuredBuffer<float3> fol_corners;
StructuredBuffer<uint> fol_normals;
StructuredBuffer<float2> fol_uvs;
StructuredBuffer<GpuWindCorner> fol_wind_corners;
StructuredBuffer<GpuWindBranch> fol_wind_branches;
StructuredBuffer<FoliageWindSrc> fol_wind_sources;
StructuredBuffer<FoliageBrush> fol_brushes;
Texture2D<float4> fol_albedo_tex;
#if !SHADOW_PASS
Texture2D<float> fol_shadow_map;
#endif
SamplerState fol_sampler;

struct VSOut
{
    float4 pos : SV_Position;
    float3 world_p : TEXCOORD0;
    float3 world_n : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float3 tint : TEXCOORD3;
    nointerpolation float fade : TEXCOORD4;
    nointerpolation uint fade_mode : TEXCOORD5;
    float pale_lift : TEXCOORD6;
    nointerpolation uint object_id : TEXCOORD7;
};

float4 projectSunShadow(float3 world_p)
{
    float3 rel = world_p - light.shadow_origin;
    float x = dot(rel, light.shadow_right) * light.shadow_inv_half;
    float y = -dot(rel, light.shadow_up) * light.shadow_inv_half;
    float z = saturate(1.0 - (dot(rel, light.shadow_fwd) + light.shadow_far * 0.5) / max(light.shadow_far, 1.0));
    return float4(x, y, z, 1.0);
}

[shader("vertex")]
VSOut vs_foliage_mesh(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    VisibleInstance vis = visible_lists[dpush.bucket_slot * dpush.max_per_bucket + iid];
    FoliageInstance inst = instances[vis.instance_id];
    FoliageSpeciesInfo sp = species_info[dpush.species_id];

    uint cidx = dpush.corner_offset + vid;
    float3 p = fol_corners[cidx];
    float3 n = folUnfoldOct16(fol_normals[cidx]);
    float2 uv = fol_uvs[cidx];
    float scale = inst.place_scale.w;
    float pale_lift = 0.0;

    // Apply density-preserving horizontal boost for distant grass/fern blades.
    if (vis.width_boost > 1.001)
    {
        float2 rel_xy = p.xy - sp.root_stiff.xy;
        p.xy = sp.root_stiff.xy + rel_xy * vis.width_boost;
    }

    // Hierarchical length-preserving vertex wind + character brushing.
    bool has_wind = fw.counts.z != 0u;
    uint obs_count = fw.counts.y;
    if (has_wind || obs_count > 0u)
    {
        GpuWindCorner wc = fol_wind_corners[cidx];
        uint branch_id = wc.branch_and_along & 0xffffu;
        float branch_along = float(wc.branch_and_along >> 16u) / 65535.0;
        float stiffness = float(wc.params_and_flags & 0xffu) / 255.0;
        float leaf_flutter = float((wc.params_and_flags >> 8u) & 0xffu) / 255.0;
        float corner_phase = float((wc.params_and_flags >> 16u) & 0xffu) / 255.0;
        uint flags = (wc.params_and_flags >> 24u) & 0xffu;
        uint role = (flags >> 2u) & 3u;
        bool is_leaf = ((flags >> 4u) & 1u) != 0u || leaf_flutter > 0.01;
        float trunk_flex = float(wc.trunk_and_dx & 0xffffu) / 65535.0;
        float3 stalk_delta = float3(
            f16tof32(wc.trunk_and_dx >> 16u),
            f16tof32(wc.dy_and_dz & 0xffffu),
            f16tof32(wc.dy_and_dz >> 16u)
        );
        float3 leaf_pivot = p - stalk_delta;

        // Evaluate wind at leaf_pivot for foliage cards so every vertex of a card sees the exact same wind!
        float3 wind_pt_local = is_leaf ? leaf_pivot : p;
        float3 inst_world = inst.place_scale.xyz + folQuatRotate(inst.turn, wind_pt_local * scale);
        float3 mean_w, mean_prev_w;
        float3 wind_w = has_wind ? folEvalWindAt(fw, fol_wind_sources, inst_world, 0.0, mean_w) : float3(0.0);
        float3 wind_prev_w = has_wind ? folEvalWindAt(fw, fol_wind_sources, inst_world, -0.55, mean_prev_w) : float3(0.0);
        float3 wind_l = folQuatRotateBack(inst.turn, wind_w);
        float3 wind_prev_l = folQuatRotateBack(inst.turn, wind_prev_w);
        float wspeed = length(wind_l);
        float wspeed_prev = length(wind_prev_l);
        float3 drive_l = wspeed > 1e-4 ? wind_l : (wspeed_prev > 1e-4 ? wind_prev_l : float3(1.0, 0.0, 0.0));
        float drive_spd = max(wspeed, wspeed_prev);
        float time = fw.mean_time.w;
        float sp_stiff = clamp(sp.root_stiff.w, 0.1, 4.0);
        float inst_phase = folHashUnit(inst.colour_meta.z ^ 0x517cc1b7u);

        // Level 3 rigid twig/leaf card flutter around its stem foot (`leaf_pivot`) — 0% card stretching!
        if (has_wind && dpush.is_middle == 0u && is_leaf && wspeed > 1e-3)
        {
            float hz = clamp(sp.wind_tuning.y, 0.5, 25.0);
            float ph = (corner_phase + inst_phase) * FOLIAGE_TAU;
            float wave = sin(time * hz * FOLIAGE_TAU + ph) + 0.42 * sin(time * hz * 1.73 * FOLIAGE_TAU + ph * 1.9);
            float slen = length(stalk_delta);
            if (slen > 1e-4)
            {
                float amp = clamp(0.016 * min(wspeed, 26.0) * rsqrt(sp_stiff), 0.0, 0.24);
                float3 wdir = wind_l / wspeed;
                float3 rax = normalize(cross(float3(0.0, 0.0, 1.0), wdir));
                float twist = amp * wave;
                p = leaf_pivot + folRotateAxis(stalk_delta, rax, twist);
                n = normalize(folRotateAxis(n, rax, twist));
                pale_lift = saturate(abs(twist) * 3.5) * sp.wind_tuning.w;
            }
        }

        // Branch hierarchy: rigid card attachment at `leaf_pivot`, child-pivot trunk welding, stiff-foot `pow(along, 2.2)`!
        uint max_hops = dpush.is_middle == 0u ? FOLIAGE_MAX_DEPTH : 2u;
        if (has_wind && branch_id < sp.branch_meta.y && branch_id != FOLIAGE_NO_BRANCH && drive_spd > 1e-4)
        {
            int cur = int(branch_id);
            float3 child_pivot = leaf_pivot;
            float3 wdir = normalize(drive_l);
            float3 side = cross(float3(0.0, 0.0, 1.0), wdir);
            float gust_delta = wspeed - wspeed_prev;
            for (uint hop = 0u; hop < max_hops; ++hop)
            {
                if (cur < 0 || uint(cur) >= sp.branch_meta.y) break;
                GpuWindBranch br = fol_wind_branches[sp.branch_meta.x + uint(cur)];
                uint lvl = br.hierarchy.y;
                uint brole = br.hierarchy.z;
                if (brole != 2u)
                {
                    float base_hz = lvl == 0u ? 0.34 : (lvl == 1u ? 0.72 : 1.48);
                    float lag_s   = lvl == 0u ? 0.00 : (lvl == 1u ? 0.14 : 0.25);
                    float max_rad = lvl == 0u ? 0.42 : (lvl == 1u ? 0.58 : 0.72);
                    float lgain   = lvl == 0u ? 0.0155 : (lvl == 1u ? 0.025 : 0.036);
                    float t_lvl = time - lag_s;
                    float ph = (br.props.z + inst_phase * 0.37 + float(cur) * 0.013) * FOLIAGE_TAU;
                    float osc = sin(t_lvl * base_hz * FOLIAGE_TAU + ph)
                        + 0.34 * sin(t_lvl * base_hz * 1.618 * FOLIAGE_TAU + ph * 1.7);
                    float stiff_eff = clamp(max(br.props.x, 0.22) * sp_stiff, 0.22, 4.0);
                    float drag = clamp(br.props.w, 0.20, 2.0);
                    float sustained = lgain * (pow(max(wspeed, 0.0), 1.16) * drag) / stiff_eff;
                    float dyn = lgain * 0.42 * (pow(max(wspeed * drag, 0.0), 1.08)) * osc / (stiff_eff * (0.65 + br.props.y));
                    float rebound = gust_delta < -0.2
                        ? clamp(gust_delta * (lvl == 0u ? 0.013 : 0.018) / stiff_eff, -0.18, 0.0)
                        : 0.0;
                    float lim = brole == 1u ? min(max_rad * 1.65, 1.05) : max_rad;
                    float angle = lim * tanh((sustained + dyn + rebound) / max(lim, 0.05));
                    // Vertical crown leader bends seamlessly as part of the trunk, never folding flat like a flag.
                    if (lvl >= 1u && br.axis_length.z > 0.65)
                    {
                        angle *= (1.0 - 0.85 * smoothstep(0.65, 0.92, br.axis_length.z));
                    }
                    float3 eff_w = drive_l + side * (drive_spd * 0.22 * sin(t_lvl * base_hz * 0.77 * FOLIAGE_TAU + ph));
                    float br_len = max(br.axis_length.w, 1e-4);
                    float strain_cap = clamp(0.024 * max(br_len, 0.05) / max(br.pivot_radius.w, 0.015), 0.04, 1.2);
                    float angle_c = clamp(angle, -strain_cap, strain_cap);
                    float s_eval = br_len;
                    if (hop == 0u)
                    {
                        if (is_leaf)
                        {
                            s_eval = br_len > 0.05
                                ? clamp(dot(leaf_pivot - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len)
                                : saturate(branch_along) * br_len;
                        }
                        else
                        {
                            s_eval = br_len > 0.05
                                ? clamp(dot(p - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len)
                                : saturate(branch_along) * br_len;
                        }
                    }
                    else if (br_len > 0.05)
                    {
                        s_eval = clamp(dot(child_pivot - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len);
                    }
                    float stiff_foot = lvl == 0u ? 0.30 : 0.0;
                    folBendCantilever(p, n, br.pivot_radius.xyz, br.axis_length.xyz, br_len, eff_w, angle_c, s_eval, stiff_foot);
                }
                child_pivot = br.pivot_radius.xyz;
                cur = asint(br.hierarchy.x);
            }
        }
        else if (has_wind && role != 2u && drive_spd > 1e-4)
        {
            // Separate grass/fern blade islands bend smoothly around their OWN root foot (`leaf_pivot`).
            float ph = (corner_phase + inst_phase) * FOLIAGE_TAU;
            float osc = sin(time * 0.9 * FOLIAGE_TAU + ph);
            float stiff = max(max(stiffness, 0.15) * sp_stiff, 0.15);
            float gust_delta = wspeed - wspeed_prev;
            float rebound = gust_delta < -0.2 ? clamp(gust_delta * 0.018 / stiff, -0.22, 0.0) : 0.0;
            float raw_a = 0.022 * wspeed * (0.72 + 0.28 * osc) / stiff + rebound;
            float base_a = 0.65 * tanh(raw_a / 0.65);
            float3 blade_root = sp.branch_meta.z != 0u ? leaf_pivot : sp.root_stiff.xyz;
            float plant_h = max(sp.bounds_max_h.z - blade_root.z, 0.15);
            float s_eval = clamp(p.z - blade_root.z, 0.0, plant_h);
            folBendCantilever(p, n, blade_root, float3(0.0, 0.0, 1.0), plant_h, drive_l, base_a, s_eval, 0.08);
        }

        // Character brush-through for grass/fern/shrubs.
        if (obs_count > 0u && role != 2u && sp.branch_meta.z != 0u)
        {
            float3 stalk_w = inst.place_scale.xyz + folQuatRotate(inst.turn, float3(sp.root_stiff.xy, sp.root_stiff.z + min(p.z - sp.root_stiff.z, 0.6)) * scale);
            for (uint oi = 0u; oi < obs_count; ++oi)
            {
                FoliageBrush obs = fol_brushes[oi];
                float rad = obs.centerRadius.w;
                float str = max(obs.velocityStrength.w, 0.0);
                if (rad <= 1e-4 || str <= 1e-4) continue;
                float3 diff = stalk_w - obs.centerRadius.xyz;
                float dist = length(diff.xy);
                float infl = rad * 1.85;
                if (dist < infl && abs(diff.z) < rad * 2.5)
                {
                    float t = saturate(1.0 - dist / infl);
                    float sm = t * t * (3.0 - 2.0 * t);
                    float3 push_l = folQuatRotateBack(inst.turn, dist > 1e-4 ? float3(diff.xy / dist, 0.0) : float3(1.0, 0.0, 0.0));
                    float bangle = clamp(sm * str * max(trunk_flex, branch_along) * 1.15, 0.0, 1.25);
                    folBendPivot(p, n, sp.root_stiff.xyz, float3(0.0, 0.0, 1.0), push_l, bangle);
                }
            }
        }
    }

    float3 world_p = inst.place_scale.xyz + folQuatRotate(inst.turn, p * scale);
    float3 world_n = normalize(folQuatRotate(inst.turn, n));
    // From middle step onward (and smoothly past 16 m), blend foliage normals toward the smooth
    // crown/bough dome normal so stands of 100+ spruces read as velvety tiers instead of twig glitter!
    bool is_fol_part = dpush.translucency > 0.01;
    if (is_fol_part)
    {
        float cam_d = length(world_p - cam.eye);
        float smooth_w = dpush.is_middle != 0u ? 0.80 : (saturate((cam_d - 16.0) / 28.0) * 0.72);
        if (smooth_w > 0.01)
        {
            float3 local_mid = 0.5 * (sp.bounds_min_r.xyz + sp.bounds_max_h.xyz);
            float3 dome_l = normalize((p - local_mid) * float3(1.0, 1.0, 0.65) + float3(0.0, 0.0, 0.55));
            float3 dome_w = normalize(folQuatRotate(inst.turn, dome_l));
            world_n = normalize(lerp(world_n, dome_w, smooth_w));
        }
    }

    o.world_p = world_p;
    o.world_n = world_n;
    o.uv = uv;
    o.tint = folUnpackTint(inst.colour_meta.x);
    o.fade = vis.fade;
    o.fade_mode = vis.mode;
    o.pale_lift = pale_lift;
    o.object_id = inst.colour_meta.w;
    o.pos = dpush.shadow_pass != 0u ? projectSunShadow(world_p) : folProjectWorld(cam, world_p);
    return o;
}

#if !SHADOW_PASS
static const float2 MESH_POISSON_8[8] = {
    float2(-0.326, -0.406), float2(-0.840, -0.074),
    float2(-0.696,  0.457), float2(-0.203,  0.621),
    float2( 0.962, -0.195), float2( 0.473, -0.480),
    float2( 0.519,  0.767), float2( 0.185, -0.893)
};

float sampleShadowPCF(float3 world_p, float3 world_n, float2 screen_xy)
{
    if (light.shadow_enabled < 0.5) return 1.0;
    float3 p = world_p + world_n * light.shadow_bias + light.sun_dir * (light.shadow_bias * 1.25);
    float4 sc = projectSunShadow(p);
    float2 uv = sc.xy * 0.5 + 0.5;
    if (any(uv <= 0.004) || any(uv >= 0.996)) return 1.0;
    float ang = ignDither(screen_xy) * FOLIAGE_TAU;
    float sn = sin(ang), cs = cos(ang);
    float2 radius = float2(2.2 / 2048.0, 2.2 / 2048.0);
    float vis = 0.0;
    for (uint k = 0u; k < 8u; ++k)
    {
        float2 o = MESH_POISSON_8[k];
        float2 rot = float2(o.x * cs - o.y * sn, o.x * sn + o.y * cs) * radius;
        vis += fol_shadow_map.SampleLevel(fol_sampler, uv + rot, 0.0) <= sc.z ? 1.0 : 0.0;
    }
    vis *= 0.125;
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    return lerp(1.0, vis, 1.0 - smoothstep(0.42, 0.495, edge));
}
#endif

#if !SHADOW_PASS && WRITE_STYLE
struct FSOut
{
    float4 color : SV_Target0;
    float4 albedo_rough : SV_Target1;
    uint2 meta : SV_Target2;
};
#endif

[shader("fragment")]
#if SHADOW_PASS
void fs_foliage_mesh(VSOut inp)
#elif WRITE_STYLE
FSOut fs_foliage_mesh(VSOut inp)
#else
float4 fs_foliage_mesh(VSOut inp) : SV_Target0
#endif
{
    if (!passFadeDither(inp.pos.xy, inp.fade, inp.fade_mode))
        discard;

    bool has_cut = (dpush.mat_cut & 1u) != 0u;
    // Wrap tiled bark/wood UVs into [0,1) so CLAMP_TO_EDGE never smears dark bark seam edges!
    float2 sample_uv = has_cut ? inp.uv : frac(inp.uv);
    float4 tex = fol_albedo_tex.Sample(fol_sampler, sample_uv);
    if (has_cut)
    {
        float cutoff = float(dpush.mat_cut >> 16u) / 65535.0;
        // Mip-coverage preservation: keeps distant needles and twigs airy without thinning out or flickering!
        float2 dx = ddx(inp.uv * 512.0);
        float2 dy = ddy(inp.uv * 512.0);
        float mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy))));
        float boosted = tex.a * (1.0 + 0.30 * min(mip, 4.0));
        if (boosted < cutoff)
            discard;
    }

#if !SHADOW_PASS
    float3 tex_lin = pow(max(tex.rgb, 0.0), 2.2);
    float3 albedo = tex_lin * float3(dpush.base_r, dpush.base_g, dpush.base_b) * inp.tint;
    float cam_d = length(inp.world_p - cam.eye);
    float mid_soft = dpush.is_middle != 0u ? 1.0 : saturate((cam_d - 18.0) / 28.0);
    // Subtle silvery-sage underside lift on twisted leaves; never clips warm gold into pink!
    if (inp.pale_lift > 0.001)
    {
        float lift = inp.pale_lift * (1.0 - 0.75 * mid_soft);
        albedo = lerp(albedo, albedo * 1.18 + float3(0.015, 0.025, 0.015), lift);
    }
    float eff_rough = lerp(dpush.roughness, max(dpush.roughness, 0.92), mid_soft);
    float eff_trans = dpush.translucency * (1.0 - 0.55 * mid_soft);
    float shadow_vis = sampleShadowPCF(inp.world_p, inp.world_n, inp.pos.xy);
    float3 col = folShade(light, inp.world_p, cam.eye, albedo, inp.world_n, eff_rough, eff_trans, 1.0, shadow_vis);
#if WRITE_STYLE
    FSOut o;
    o.color = float4(col, 1.0);
    o.albedo_rough = float4(albedo, eff_rough);
    o.meta = uint2(fastPackOct16(normalize(inp.world_n)), inp.object_id);
    return o;
#else
    return float4(col, 1.0);
#endif
#endif
}
