// Prefiltered anisotropic SGGX micro-voxel cluster rasterizer for far foliage & horizon ridges.
// Renders each occupied micro-voxel as a soft camera-facing splat with:
//   - 3-axis anisotropic directional coverage (keeps airy silhouettes, zero blocky cubes!)
//   - SGGX-style normal distribution (rotates smoothly with sun direction + backlit canopy glow!)
//   - Interior crown AO + wind gust wave lean + high-frequency foliage shimmer visible from afar
//   - Complementary screen-space IGN dither cross-fade against Middle LOD (zero popping!)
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

struct VoxelDrawPush
{
    uint species_id;
    uint bucket_slot;   // visible_lists bucket
    uint first_voxel;   // start in fol_voxels
    uint voxel_count;   // occupied voxels per tree (fine or coarse)
    uint dims_x;
    uint dims_y;
    uint dims_z;
    uint shadow_pass;
    uint max_per_bucket;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};
[[vk::push_constant]] ConstantBuffer<VoxelDrawPush> vpush;

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
ConstantBuffer<FoliageWind> fw;
StructuredBuffer<FoliageInstance> instances;
StructuredBuffer<FoliageSpeciesInfo> species_info;
StructuredBuffer<VisibleInstance> visible_lists;
StructuredBuffer<FoliageVoxelGpu> fol_voxels;
StructuredBuffer<FoliageWindSrc> fol_wind_sources;
#if !SHADOW_PASS
Texture2D<float> fol_shadow_map;
SamplerState fol_sampler;
#endif

static const float2 QUAD_CORNERS[6] = {
    float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
    float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
};

struct VSOut
{
    float4 pos : SV_Position;
    float2 q_uv : TEXCOORD0;
    float3 world_p : TEXCOORD1;
    nointerpolation float3 world_n : TEXCOORD2;
    nointerpolation float3 albedo : TEXCOORD3;
    nointerpolation float4 props : TEXCOORD4; // [sigma_dir, spread, translucency, ao]
    nointerpolation float4 fade_info : TEXCOORD5; // [fade, mode_f, shimmer_phase, roughness]
    nointerpolation uint object_id : TEXCOORD6;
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
VSOut vs_foliage_voxel(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    uint vox_local = vid / 6u;
    uint corner_id = vid % 6u;
    VisibleInstance vis = visible_lists[vpush.bucket_slot * vpush.max_per_bucket + iid];
    FoliageInstance inst = instances[vis.instance_id];
    FoliageSpeciesInfo sp = species_info[vpush.species_id];
    FoliageVoxelGpu v = fol_voxels[vpush.first_voxel + vox_local];

    float3 bmin = sp.bounds_min_r.xyz;
    float3 bmax = sp.bounds_max_h.xyz;
    float3 bsize = max(bmax - bmin, float3(1e-3));
    float3 dims = float3(float(vpush.dims_x), float(vpush.dims_y), float(vpush.dims_z));
    float3 step = bsize / dims;

    uint cx = v.cell_packed & 0x3ffu;
    uint cy = (v.cell_packed >> 10u) & 0x3ffu;
    uint cz = (v.cell_packed >> 20u) & 0x3ffu;

    // Signed subcell centroid offset [-0.5..0.5] eliminates blocky grid stair-stepping!
    int ox_i = int(v.subcell_offset << 24u) >> 24;
    int oy_i = int(v.subcell_offset << 16u) >> 24;
    int oz_i = int(v.subcell_offset << 8u) >> 24;
    float3 sub_off = float3(float(ox_i), float(oy_i), float(oz_i)) / 127.0 * 0.5;
    float3 local_p = bmin + (float3(float(cx), float(cy), float(cz)) + 0.5 + sub_off) * step;

    // Unpack mean normal, SGGX spread, translucency, albedo, directional coverage, wind binding.
    int nx_i = int(v.normal_spread << 24u) >> 24;
    int ny_i = int(v.normal_spread << 16u) >> 24;
    float3 local_n = folUnfoldOct8(nx_i, ny_i);
    float spread = float((v.normal_spread >> 16u) & 0xffu) / 255.0;
    float trans = float((v.normal_spread >> 24u) & 0xffu) / 255.0;

    float3 alb_root = float3(
        float(v.albedo_rough & 0xffu),
        float((v.albedo_rough >> 8u) & 0xffu),
        float((v.albedo_rough >> 16u) & 0xffu)
    ) / 255.0;
    float3 albedo = alb_root * alb_root * folUnpackTint(inst.colour_meta.x);
    float rough = float((v.albedo_rough >> 24u) & 0xffu) / 255.0;

    float3 sigma_xyz = float3(
        float(v.coverage_xyz_leaf & 0xffu),
        float((v.coverage_xyz_leaf >> 8u) & 0xffu),
        float((v.coverage_xyz_leaf >> 16u) & 0xffu)
    ) / 255.0;
    float leaf_share = float((v.coverage_xyz_leaf >> 24u) & 0xffu) / 255.0;

    float trunk_flex = float(v.wind_meta & 0xffu) / 255.0;
    float phase = float((v.wind_meta >> 16u) & 0xffu) / 255.0;
    float scale = inst.place_scale.w;

    // Distant wind gust lean + high-frequency crown shimmer!
    float shimmer_mod = 0.0;
    if (fw.counts.z != 0u)
    {
        float3 inst_mid_w = inst.place_scale.xyz + folQuatRotate(inst.turn, local_p * scale);
        float3 mean_w;
        float3 wind_w = folEvalWindAt(fw, fol_wind_sources, inst_mid_w, 0.0, mean_w);
        float3 wind_l = folQuatRotateBack(inst.turn, wind_w);
        float wspeed = length(wind_l);
        if (wspeed > 1e-3)
        {
            float sp_stiff = clamp(sp.root_stiff.w, 0.1, 4.0);
            float iph = folHashUnit(inst.colour_meta.z ^ 0x517cc1b7u);
            float time = fw.mean_time.w;
            float lean_osc = 0.72 + 0.28 * sin(time * 0.35 * FOLIAGE_TAU + iph * FOLIAGE_TAU);
            float angle = 0.40 * tanh(0.017 * pow(wspeed, 1.16) * lean_osc / (sp_stiff * 0.40)) * pow(trunk_flex, 1.25);
            folBendPivot(local_p, local_n, sp.root_stiff.xyz, float3(0.0, 0.0, 1.0), wind_l, angle);
            // Subtle wind shimmer on distant ridges without high-contrast glitter.
            float shim = sin(time * 3.6 * FOLIAGE_TAU + (phase + iph) * FOLIAGE_TAU);
            float shim_amp = min(wspeed * 0.008, 0.10) * leaf_share * trunk_flex;
            local_p += float3(shim * shim_amp * 0.6, cos(time * 3.1 * FOLIAGE_TAU + phase * FOLIAGE_TAU) * shim_amp * 0.6, 0.0);
            shimmer_mod = shim * min(wspeed * 0.009, 0.06) * leaf_share * sp.wind_tuning.w;
        }
    }

    float3 world_center = inst.place_scale.xyz + folQuatRotate(inst.turn, local_p * scale);
    float3 world_n = normalize(folQuatRotate(inst.turn, local_n));

    // Directional projected coverage along the viewing ray (anisotropic SGGX cross-section!).
    float3 view_world = normalize(cam.eye - world_center);
    float3 view_local = abs(folQuatRotateBack(inst.turn, view_world));
    float sigma_dir = saturate(dot(view_local, sigma_xyz) / max(view_local.x + view_local.y + view_local.z, 1e-4) * 1.35);

    // Camera-facing micro-voxel splat billboard scaled by calibrated radius_scale.
    float cell_r = max(step.x, max(step.y, step.z)) * scale * v.radius_scale;
    float2 q = QUAD_CORNERS[corner_id];
    float3 b_right = vpush.shadow_pass != 0u ? light.shadow_right : cam.right;
    float3 b_up    = vpush.shadow_pass != 0u ? light.shadow_up    : cam.up;
    float3 world_p = world_center + (b_right * q.x + b_up * q.y) * cell_r;

    o.pos = vpush.shadow_pass != 0u ? projectSunShadow(world_p) : folProjectWorld(cam, world_p);
    o.q_uv = q;
    o.world_p = world_p;
    o.world_n = world_n;
    o.albedo = albedo * (1.0 + shimmer_mod);
    o.props = float4(sigma_dir, spread, trans, v.ao);
    o.fade_info = float4(vis.fade, float(vis.mode), phase, rough);
    o.object_id = inst.colour_meta.w;
    return o;
}

#if !SHADOW_PASS
float sampleVoxelShadow(float3 world_p)
{
    if (light.shadow_enabled < 0.5) return 1.0;
    float4 sc = projectSunShadow(world_p + light.sun_dir * (light.shadow_bias * 2.5));
    float2 uv = sc.xy * 0.5 + 0.5;
    if (any(uv <= 0.002) || any(uv >= 0.998)) return 1.0;
    return fol_shadow_map.SampleLevel(fol_sampler, uv, 0.0) <= sc.z ? 1.0 : 0.25;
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
void fs_foliage_voxel(VSOut inp)
#elif WRITE_STYLE
FSOut fs_foliage_voxel(VSOut inp)
#else
float4 fs_foliage_voxel(VSOut inp) : SV_Target0
#endif
{
    float r2 = dot(inp.q_uv, inp.q_uv);
    if (r2 > 1.0) discard;

    float fade = inp.fade_info.x;
    uint mode = uint(inp.fade_info.y + 0.5);
    if (!passFadeDither(inp.pos.xy, fade, mode))
        discard;

    // Anisotropic directional coverage stipple: keeps outer crown edges airy against the sky!
    float sigma = inp.props.x;
    float radial = sqrt(max(1.0 - r2, 0.0));
    float cov = saturate(sigma * radial * 1.45);
    if (cov < ignDither(inp.pos.xy + float2(inp.fade_info.z * 37.0, inp.fade_info.z * 19.0)))
        discard;

#if !SHADOW_PASS
    // Calm bough-averaged dome normal so distant stands read as cohesive velvety taiga (zero glitter!).
    float spread = inp.props.y;
    float3 dome_n = normalize(inp.world_n + (cam.right * inp.q_uv.x + cam.up * inp.q_uv.y) * (spread * 0.16));
    float shadow_vis = sampleVoxelShadow(inp.world_p);
    float eff_rough = max(inp.fade_info.w, 0.92);
    float3 col = folShade(
        light,
        inp.world_p,
        cam.eye,
        inp.albedo,
        dome_n,
        eff_rough,
        inp.props.z * 0.45,
        inp.props.w,
        shadow_vis
    );
#if WRITE_STYLE
    FSOut o;
    o.color = float4(col, 1.0);
    o.albedo_rough = float4(inp.albedo, eff_rough);
    o.meta = uint2(fastPackOct16(dome_n), inp.object_id);
    return o;
#else
    return float4(col, 1.0);
#endif
#endif
}
