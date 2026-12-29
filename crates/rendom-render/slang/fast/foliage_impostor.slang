// Octahedral 3-view blended impostor rasterizer for head-to-head comparison against Prefiltered Voxels.
// Each far tree is 1 billboard quad (2 triangles) blending the 3 nearest hemi-octahedral views
// with live directional sun lighting, sky hemisphere, aerial fog, and wind-gust lean.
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

struct ImpostorDrawPush
{
    uint species_id;
    uint bucket_slot;
    uint shadow_pass;
    uint max_per_bucket;
};
[[vk::push_constant]] ConstantBuffer<ImpostorDrawPush> ipush;

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
ConstantBuffer<FoliageWind> fw;
StructuredBuffer<FoliageInstance> instances;
StructuredBuffer<FoliageSpeciesInfo> species_info;
StructuredBuffer<VisibleInstance> visible_lists;
StructuredBuffer<FoliageWindSrc> fol_wind_sources;
Texture2D<float4> imp_albedo_atlas;
Texture2D<float4> imp_normal_atlas;
#if !SHADOW_PASS
Texture2D<float> fol_shadow_map;
#endif
SamplerState fol_sampler;

static const float2 IMP_QUAD[6] = {
    float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
    float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0)
};

struct VSOut
{
    float4 pos : SV_Position;
    float2 local_uv : TEXCOORD0;
    float3 world_p : TEXCOORD1;
    nointerpolation float3 tint : TEXCOORD2;
    nointerpolation float4 turn : TEXCOORD3;
    nointerpolation float3 view_local : TEXCOORD4;
    nointerpolation float4 grid_fade : TEXCOORD5; // [grid, hemi, fade, mode]
    nointerpolation uint object_id : TEXCOORD6;
};

float2 dirToHemiOct(float3 d)
{
    d.z = max(d.z, 0.0);
    float s = max(abs(d.x) + abs(d.y) + d.z, 1e-5);
    float2 p = d.xy / s;
    return float2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

float4 projectSunShadow(float3 world_p)
{
    float3 rel = world_p - light.shadow_origin;
    float x = dot(rel, light.shadow_right) * light.shadow_inv_half;
    float y = -dot(rel, light.shadow_up) * light.shadow_inv_half;
    float z = saturate(1.0 - (dot(rel, light.shadow_fwd) + light.shadow_far * 0.5) / max(light.shadow_far, 1.0));
    return float4(x, y, z, 1.0);
}

[shader("vertex")]
VSOut vs_foliage_impostor(uint vid : SV_VertexID, uint iid : SV_InstanceID)
{
    VSOut o;
    VisibleInstance vis = visible_lists[ipush.bucket_slot * ipush.max_per_bucket + iid];
    FoliageInstance inst = instances[vis.instance_id];
    FoliageSpeciesInfo sp = species_info[ipush.species_id];

    float scale = inst.place_scale.w;
    float3 center_l = sp.impostor_info.xyz;
    float radius = sp.impostor_info.w * scale;
    float3 world_center = inst.place_scale.xyz + folQuatRotate(inst.turn, center_l * scale);

    // Subtle wind-gust lean on the impostor top corners.
    float2 q = IMP_QUAD[vid % 6u];
    float3 lean_w = float3(0.0);
    if (fw.counts.z != 0u && q.y > 0.0)
    {
        float3 mean_w;
        float3 wind_w = folEvalWindAt(fw, fol_wind_sources, world_center, 0.0, mean_w);
        float wspeed = length(wind_w);
        if (wspeed > 1e-3)
        {
            float iph = folHashUnit(inst.colour_meta.z ^ 0x517cc1b7u);
            float osc = 0.72 + 0.28 * sin(fw.mean_time.w * 0.35 * FOLIAGE_TAU + iph * FOLIAGE_TAU);
            lean_w = normalize(wind_w) * min(0.022 * wspeed * osc * radius / max(sp.root_stiff.w, 0.2), radius * 0.35);
        }
    }

    float3 view_dir = normalize(cam.eye - world_center);
    float3 up_hint = abs(view_dir.z) < 0.98 ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
    float3 b_right = normalize(cross(up_hint, view_dir));
    float3 b_up = cross(view_dir, b_right);
    if (ipush.shadow_pass != 0u)
    {
        b_right = light.shadow_right;
        b_up = light.shadow_up;
        view_dir = normalize(light.sun_dir);
    }

    float3 world_p = world_center + (b_right * q.x + b_up * q.y) * radius + lean_w;
    o.pos = ipush.shadow_pass != 0u ? projectSunShadow(world_p) : folProjectWorld(cam, world_p);
    o.local_uv = float2(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
    o.world_p = world_p;
    o.tint = folUnpackTint(inst.colour_meta.x);
    o.turn = inst.turn;
    o.view_local = normalize(folQuatRotateBack(inst.turn, view_dir));
    o.grid_fade = float4(float(sp.impostor_grid.x), float(sp.impostor_grid.z), vis.fade, float(vis.mode));
    o.object_id = inst.colour_meta.w;
    return o;
}

void sampleTile(float2 grid_coord, float grid, float2 uv, out float4 aa, out float4 nd)
{
    float2 tile = clamp(grid_coord, float2(0.0), float2(grid - 1.0));
    float2 atlas_uv = (tile + clamp(uv, float2(0.005), float2(0.995))) / grid;
    aa = imp_albedo_atlas.Sample(fol_sampler, atlas_uv);
    nd = imp_normal_atlas.Sample(fol_sampler, atlas_uv);
}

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
void fs_foliage_impostor(VSOut inp)
#elif WRITE_STYLE
FSOut fs_foliage_impostor(VSOut inp)
#else
float4 fs_foliage_impostor(VSOut inp) : SV_Target0
#endif
{
    float fade = inp.grid_fade.z;
    uint mode = uint(inp.grid_fade.w + 0.5);
    if (!passFadeDither(inp.pos.xy, fade, mode))
        discard;

    float grid = max(inp.grid_fade.x, 1.0);
    float2 oct_uv = dirToHemiOct(inp.view_local) * (grid - 1.0);
    float2 cell = floor(oct_uv);
    float2 f = frac(oct_uv);

    // 3-view barycentric triangle blend in octahedral grid (smooth parallax without hard snapping).
    float2 t0 = cell;
    float2 t1 = cell + float2(1.0, 1.0);
    float2 t2 = f.x > f.y ? (cell + float2(1.0, 0.0)) : (cell + float2(0.0, 1.0));
    float w2 = abs(f.x - f.y);
    float w1 = min(f.x, f.y);
    float w0 = max(1.0 - w1 - w2, 0.0);

    float4 aa0, nd0, aa1, nd1, aa2, nd2;
    sampleTile(t0, grid, inp.local_uv, aa0, nd0);
    sampleTile(t1, grid, inp.local_uv, aa1, nd1);
    sampleTile(t2, grid, inp.local_uv, aa2, nd2);

    float alpha = aa0.a * w0 + aa1.a * w1 + aa2.a * w2;
    if (alpha < 0.42) discard;

#if !SHADOW_PASS
    float wsum = max(aa0.a * w0 + aa1.a * w1 + aa2.a * w2, 1e-4);
    float3 srgb = (aa0.rgb * (aa0.a * w0) + aa1.rgb * (aa1.a * w1) + aa2.rgb * (aa2.a * w2)) / wsum;
    float3 albedo = pow(max(srgb, 0.0), 2.2) * inp.tint;
    float3 n_raw = ((nd0.xyz * 2.0 - 1.0) * (aa0.a * w0) + (nd1.xyz * 2.0 - 1.0) * (aa1.a * w1) + (nd2.xyz * 2.0 - 1.0) * (aa2.a * w2)) / wsum;
    float3 world_n = normalize(folQuatRotate(inp.turn, length(n_raw) > 1e-4 ? normalize(n_raw) : float3(0.0, 0.0, 1.0)));

    float shadow_vis = 1.0;
    if (light.shadow_enabled > 0.5)
    {
        float4 sc = projectSunShadow(inp.world_p + light.sun_dir * (light.shadow_bias * 2.0));
        float2 suv = sc.xy * 0.5 + 0.5;
        if (all(suv > 0.002) && all(suv < 0.998))
            shadow_vis = fol_shadow_map.SampleLevel(fol_sampler, suv, 0.0) <= sc.z ? 1.0 : 0.3;
    }

    float3 col = folShade(light, inp.world_p, cam.eye, albedo, world_n, 0.78, 0.35, 0.90, shadow_vis);
#if WRITE_STYLE
    FSOut o;
    o.color = float4(col, 1.0);
    o.albedo_rough = float4(albedo, 0.78);
    o.meta = uint2(fastPackOct16(world_n), inp.object_id);
    return o;
#else
    return float4(col, 1.0);
#endif
#endif
}
