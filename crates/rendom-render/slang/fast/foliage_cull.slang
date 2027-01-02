// GPU frustum culling & screen-coverage LOD classification for up to 1,050,000+ plant instances
// (50,000 trees + 1,000,000 grass/fern/understory plants).
// Emits compact visible instance lists + atomic indirect draw counts with zero CPU loop!
#include "foliage_common.slang"
#ifdef HIDDEN_QUERY
#include "hidden.slang"
#endif

struct CullParams
{
    uint instance_count;
    uint species_count;
    uint max_per_bucket; // stride in visible_lists per (species * 4 + bucket)
    uint force_lod;      // 0 = auto, 1 = force near, 2 = force middle, 3 = force far fine, 4 = force far coarse
    float near_lo_px;    // default 90.0
    float near_hi_px;    // default 140.0
    float far_lo_px;     // default 20.0
    float far_hi_px;     // default 36.0
    float horizon_px;    // default 6.0
    float min_px;        // default 1.0
    float grass_near_px; // default 14.0
    float grass_min_px;  // default 3.5
};
RENDOM_PUSH_CONSTANT ConstantBuffer<CullParams> cparams;

ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
StructuredBuffer<FoliageInstance> instances;
StructuredBuffer<FoliageSpeciesInfo> species_info;

// 4 buckets per species: [0]=near, [1]=middle, [2]=far_fine, [3]=far_coarse
// Plus 1 shadow bucket per species at [species_count * 4 + species_id].
RWStructuredBuffer<VisibleInstance> visible_lists;
// Per-bucket atomic counters: count = species_count * 5.
RWStructuredBuffer<uint> bucket_counts;

bool inFrustum(float3 center, float radius)
{
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
    {
        if (dot(cam.planes[i].xyz, center) + cam.planes[i].w < -radius)
            return false;
    }
    return true;
}

void pushVisible(uint bucket_slot, VisibleInstance v)
{
    uint dst;
    InterlockedAdd(bucket_counts[bucket_slot], 1u, dst);
    if (dst < cparams.max_per_bucket)
    {
        visible_lists[bucket_slot * cparams.max_per_bucket + dst] = v;
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint idx = id.x;
    if (idx >= cparams.instance_count) return;

    FoliageInstance inst = instances[idx];
    uint sp_id = inst.colour_meta.y;
    if (sp_id >= cparams.species_count) return;
    FoliageSpeciesInfo sp = species_info[sp_id];

    float scale = inst.place_scale.w;
    if (scale <= 1e-4) return;
    float3 local_mid = 0.5 * (sp.bounds_min_r.xyz + sp.bounds_max_h.xyz);
    float3 world_mid = inst.place_scale.xyz + folQuatRotate(inst.turn, local_mid * scale);
    float radius = sp.bounds_min_r.w * scale;

    // 1. Directional sun shadow frustum check (near/mid valley trees in front of camera cast moving shadows).
    if (light.shadow_enabled > 0.5 && sp.branch_meta.z == 0u)
    {
        float cam_fwd_d = dot(world_mid - cam.eye, cam.forward);
        if (cam_fwd_d > -15.0 && cam_fwd_d < 115.0)
        {
            float3 srel = world_mid - light.shadow_origin;
            float sx = abs(dot(srel, light.shadow_right)) * light.shadow_inv_half;
            float sy = abs(dot(srel, light.shadow_up)) * light.shadow_inv_half;
            if (sx <= 1.04 && sy <= 1.04)
            {
                VisibleInstance sv = { idx, 1.0, 1.0, 0u };
                pushVisible(cparams.species_count * 4u + sp_id, sv);
            }
        }
    }

    // 2. Camera frustum cull.
    // Mirror-only instances keep their shadow entry and never enter a camera bucket.
    if ((inst.colour_meta.x & FOLIAGE_MIRROR_ONLY) != 0u) return;
    if (!inFrustum(world_mid, radius * 1.15)) return;
#ifdef HIDDEN_QUERY
    // Grass can be widened, and alternate levels may extend beyond the near mesh.
    // The Rust recorder also requires wind and brush interactions to be inactive.
    if (sp.branch_meta.z == 0u && sp.lod_counts.y == 0u && sp.lod_counts.z == 0u
        && sp.impostor_grid.x == 0u
        && hiddenBox(world_mid, float3(radius), largestComponent(abs(inst.place_scale.xyz)), 3u, 1u)) return;
#endif

    float dist = max(length(world_mid - cam.eye), 0.1);
    float px_diam = (2.0 * radius) / max(dist * cam.pixel_per_m, 1e-6);

    uint base_slot = sp_id * 4u;
    bool has_mid = sp.lod_counts.y > 0u;
    bool has_far = sp.lod_counts.z > 0u || sp.impostor_grid.x > 0u;
    bool has_coarse = sp.lod_counts.w > 0u;

    // Forced LOD mode for exact side-by-side Near / Middle / Voxels / Impostors proof comparisons.
    if (cparams.force_lod != 0u)
    {
        uint b = min(cparams.force_lod - 1u, 3u);
        if (b == 1u && !has_mid) b = 0u;
        if (b == 2u && !has_far) b = has_mid ? 1u : 0u;
        if (b == 3u && !has_coarse) b = has_far ? 2u : 0u;
        VisibleInstance v = { idx, 1.0, 1.0, 0u };
        pushVisible(base_slot + b, v);
        return;
    }

    // 3. Understory small plants (grass / fern / moss): density-preserving stochastic thinning!
    if (sp.branch_meta.z != 0u)
    {
        if (px_diam < cparams.grass_min_px) return;
        if (px_diam >= cparams.grass_near_px)
        {
            VisibleInstance v = { idx, 1.0, 1.0, 0u };
            pushVisible(base_slot + 0u, v);
        }
        else
        {
            float t = saturate((px_diam - cparams.grass_min_px) / max(cparams.grass_near_px - cparams.grass_min_px, 0.1));
            float keep_prob = clamp(t * t * t, 0.04, 1.0);
            float h = folHashUnit(inst.colour_meta.z ^ 0x6c8e9cf5u);
            if (h <= keep_prob)
            {
                float boost = min(rsqrt(keep_prob), 2.8);
                VisibleInstance v = { idx, saturate(t * 1.4), boost, t < 0.35 ? 1u : 0u };
                pushVisible(base_slot + 0u, v);
            }
        }
        return;
    }

    // 4. Trees & shrubs: seamless dithered coverage cross-fade across Near -> Middle -> Far Fine -> Horizon Coarse.
    if (px_diam < cparams.min_px) return;

    if (px_diam >= cparams.near_hi_px || (!has_mid && !has_far))
    {
        VisibleInstance v = { idx, 1.0, 1.0, 0u };
        pushVisible(base_slot + 0u, v);
    }
    else if (px_diam >= cparams.near_lo_px && has_mid)
    {
        float f = saturate((px_diam - cparams.near_lo_px) / max(cparams.near_hi_px - cparams.near_lo_px, 1.0));
        VisibleInstance vn = { idx, f, 1.0, 1u };
        VisibleInstance vm = { idx, 1.0 - f, 1.0, 2u };
        pushVisible(base_slot + 0u, vn);
        pushVisible(base_slot + 1u, vm);
    }
    else if (px_diam >= cparams.far_hi_px || !has_far)
    {
        VisibleInstance v = { idx, 1.0, 1.0, 0u };
        pushVisible(base_slot + (has_mid ? 1u : 0u), v);
    }
    else if (px_diam >= cparams.far_lo_px)
    {
        float f = saturate((px_diam - cparams.far_lo_px) / max(cparams.far_hi_px - cparams.far_lo_px, 1.0));
        VisibleInstance vm = { idx, f, 1.0, 1u };
        VisibleInstance vf = { idx, 1.0 - f, 1.0, 2u };
        pushVisible(base_slot + (has_mid ? 1u : 0u), vm);
        pushVisible(base_slot + 2u, vf);
    }
    else if (px_diam >= cparams.horizon_px || !has_coarse)
    {
        VisibleInstance v = { idx, 1.0, 1.0, 0u };
        pushVisible(base_slot + 2u, v);
    }
    else
    {
        VisibleInstance v = { idx, 1.0, 1.0, 0u };
        pushVisible(base_slot + 3u, v);
    }
}
