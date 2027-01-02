// GPU frustum culling & screen-coverage LOD classification for up to 1,050,000+ plant instances
// (50,000 trees + 1,000,000 grass/fern/understory plants).
// Classify fixed source chunks. The indirect pass scans chunk counts before compact scatters rows.
#include "foliage_common.slang"
#ifdef HIDDEN_QUERY
#include "hidden.slang"
#endif

struct CullParams
{
    uint chunk_count;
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

static const uint CHUNK_SIZE = 256u;
static const uint CHUNK_WORDS = CHUNK_SIZE / 32u;
static const uint BUCKETS = 5u;
static const uint MASK_WORDS = BUCKETS * CHUNK_WORDS;

struct CullChunk { uint first; uint count; uint species; };

struct Pick
{
    uint buckets;
    float fade;
    float boost;
    uint mode;
};

StructuredBuffer<CullChunk> chunks;

uint chunkIndex(uint3 group)
{
    return group.x + 32768u * group.y;
}

#ifndef FOLIAGE_COMPACT
ConstantBuffer<FoliageCam> cam;
ConstantBuffer<FoliageLight> light;
StructuredBuffer<FoliageInstance> instances;
StructuredBuffer<FoliageSpeciesInfo> species_info;
RWStructuredBuffer<Pick> picks;
RWStructuredBuffer<uint> chunk_counts;
RWStructuredBuffer<uint> chunk_masks;
groupshared uint membership[CHUNK_SIZE];
groupshared uint word_counts[MASK_WORDS];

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

void classify(FoliageInstance inst, uint sp_id, inout Pick pick)
{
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
                pick.buckets |= 1u << 4u;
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
        pick.buckets |= 1u << b;
        return;
    }

    // 3. Understory small plants (grass / fern / moss): density-preserving stochastic thinning!
    if (sp.branch_meta.z != 0u)
    {
        if (px_diam < cparams.grass_min_px) return;
        if (px_diam >= cparams.grass_near_px)
        {
            pick.buckets |= 1u << 0u;
        }
        else
        {
            float t = saturate((px_diam - cparams.grass_min_px) / max(cparams.grass_near_px - cparams.grass_min_px, 0.1));
            float keep_prob = clamp(t * t * t, 0.04, 1.0);
            float h = folHashUnit(inst.colour_meta.z ^ 0x6c8e9cf5u);
            if (h <= keep_prob)
            {
                float boost = min(rsqrt(keep_prob), 2.8);
                pick.buckets |= 1u;
                pick.fade = saturate(t * 1.4);
                pick.boost = boost;
                pick.mode = t < 0.35 ? 1u : 0u;
            }
        }
        return;
    }

    // 4. Trees & shrubs: seamless dithered coverage cross-fade across Near -> Middle -> Far Fine -> Horizon Coarse.
    if (px_diam < cparams.min_px) return;

    if (px_diam >= cparams.near_hi_px || (!has_mid && !has_far))
    {
        pick.buckets |= 1u << 0u;
    }
    else if (px_diam >= cparams.near_lo_px && has_mid)
    {
        float f = saturate((px_diam - cparams.near_lo_px) / max(cparams.near_hi_px - cparams.near_lo_px, 1.0));
        pick.buckets |= 3u;
        pick.fade = f;
        pick.mode = 1u;
    }
    else if (px_diam >= cparams.far_hi_px || !has_far)
    {
        pick.buckets |= 1u << (has_mid ? 1u : 0u);
    }
    else if (px_diam >= cparams.far_lo_px)
    {
        float f = saturate((px_diam - cparams.far_lo_px) / max(cparams.far_hi_px - cparams.far_lo_px, 1.0));
        pick.buckets |= (1u << (has_mid ? 1u : 0u)) | (1u << 2u);
        pick.fade = f;
        pick.mode = 1u;
    }
    else if (px_diam >= cparams.horizon_px || !has_coarse)
    {
        pick.buckets |= 1u << 2u;
    }
    else
    {
        pick.buckets |= 1u << 3u;
    }
}

[shader("compute")] [numthreads(CHUNK_SIZE, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint chunk_id = chunkIndex(group);
    if (chunk_id >= cparams.chunk_count) return;
    CullChunk chunk = chunks[chunk_id];
    Pick pick = { 0u, 1.0, 1.0, 0u };
    if (lane < chunk.count)
    {
        uint idx = chunk.first + lane;
        classify(instances[idx], chunk.species, pick);
        picks[idx] = pick;
    }

    // One bit per source row and bucket. Transpose the shared inputs so parallel words
    // read different banks without relying on the device's subgroup lane order.
    membership[(lane & 31u) * CHUNK_WORDS + (lane >> 5u)] = pick.buckets;
    GroupMemoryBarrierWithGroupSync();
    if (lane < MASK_WORDS)
    {
        uint word = lane % CHUNK_WORDS;
        uint bucket = lane / CHUNK_WORDS;
        uint mask = 0u;
        [unroll]
        for (uint bit = 0u; bit < 32u; ++bit)
            mask |= ((membership[bit * CHUNK_WORDS + word] >> bucket) & 1u) << bit;
        chunk_masks[chunk_id * MASK_WORDS + lane] = mask;
        word_counts[lane] = countbits(mask);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < BUCKETS)
    {
        uint count = 0u;
        [unroll]
        for (uint word = 0u; word < CHUNK_WORDS; ++word)
            count += word_counts[lane * CHUNK_WORDS + word];
        chunk_counts[chunk_id * BUCKETS + lane] = count;
    }
}
#else
StructuredBuffer<Pick> picks;
StructuredBuffer<uint> chunk_masks;
StructuredBuffer<uint> chunk_offsets;
RWStructuredBuffer<VisibleInstance> visible_lists;
groupshared uint masks[MASK_WORDS];

[shader("compute")] [numthreads(CHUNK_SIZE, 1, 1)]
void compact(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint chunk_id = chunkIndex(group);
    if (chunk_id >= cparams.chunk_count) return;
    CullChunk chunk = chunks[chunk_id];
    if (lane < MASK_WORDS)
        masks[lane] = chunk_masks[chunk_id * MASK_WORDS + lane];
    GroupMemoryBarrierWithGroupSync();

    if (lane >= chunk.count) return;
    uint idx = chunk.first + lane;
    Pick pick = picks[idx];
    uint first_camera = uint(firstbitlow(pick.buckets & 15u));
    uint word = lane >> 5u;
    uint earlier = (1u << (lane & 31u)) - 1u;
    for (uint pending = pick.buckets; pending != 0u; pending &= pending - 1u)
    {
        uint bucket = uint(firstbitlow(pending));
        uint base = bucket * CHUNK_WORDS;
        uint rank = chunk_offsets[chunk_id * BUCKETS + bucket] + countbits(masks[base + word] & earlier);
        for (uint i = 0u; i < word; ++i)
            rank += countbits(masks[base + i]);
        if (rank >= cparams.max_per_bucket) continue;

        // This is the output ordering boundary. Rank in source order decides which rows fit.
        bool shadow = bucket == 4u;
        uint slot = shadow ? cparams.species_count * 4u + chunk.species : chunk.species * 4u + bucket;
        VisibleInstance visible = { idx, 1.0, 1.0, 0u };
        if (!shadow)
        {
            bool second = bucket != first_camera;
            visible.fade = second ? 1.0 - pick.fade : pick.fade;
            visible.width_boost = pick.boost;
            visible.mode = second ? 2u : pick.mode;
        }
        visible_lists[slot * cparams.max_per_bucket + rank] = visible;
    }
}
#endif
