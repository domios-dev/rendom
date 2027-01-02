// GPU hierarchical spatial cell culler (192 m parent clusters -> 48 m Morton cells -> per-instance)
// emitting compact indirect draw lists for static Build::Copies meshes and ground-plant boxes.
import piece;
#ifdef HIDDEN_QUERY
#include "hidden.slang"
#endif

static const uint CELL_SMALL_FADE = 1u;
static const uint CELL_HAS_VOXELS = 2u;
static const uint CELL_IS_BOX     = 4u;
static const uint CHUNK_SIZE      = 256u;
static const uint NO_CMD          = 0xffffffffu;

struct CullParams
{
    float4 planes[5];
    float3 eye;
    float z_near;
    float3 forward;
    float proj_y_1080;
    float3 up;
    float proj_x_1080;
    float3 right;
    float small_fade_lo;
    float small_fade_hi;
    float large_cull_px;
    float voxel_lo_px;
    float voxel_hi_px;
    uint cell_count;
    uint batch_count;
    uint mesh_cmd_count;
    uint box_cmd_count;
    uint work_item_cap;
    uint far_cell_cap;
    uint _pad0;
    uint _pad1;
};

struct ParentCluster
{
    float3 bounds_min;
    uint first_cell;
    float3 bounds_max;
    uint cell_count;
};

// Shared 32-byte CellHeader contract (aligned with foliage_voxel / rendom grow 48 m Morton cells).
struct CellHeader
{
    float3 bounds_min;
    uint first_instance;
    float3 bounds_max;
    uint instance_count;
};

struct CellMeta
{
    uint batch_idx;
    uint parent_idx;
    float max_height;
    float max_xy_diam;
    uint flags;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct InstanceCull
{
    float3 center;
    float radius;
    uint row;
    float height;
    float xy_diam;
    uint hash;
};

struct BatchMeta
{
    uint base_offset;
    uint solid_cmd_idx;
    uint cutout_cmd_idx;
    uint box_cmd_idx;
    uint first_triangle;
    uint solid_count;
    uint triangle_count;
    uint first_corner;
};

struct WorkItem
{
    uint cell_idx;
    uint first_inst;
    uint inst_count;
    uint fully_inside;
};

struct FarCellEmit
{
    uint cell_idx;
    uint batch_idx;
    float blend;
    uint _pad;
};

struct DrawIndexedCmd
{
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int vertexOffset;
    uint firstInstance;
};

struct DrawBoxCmd
{
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

ConstantBuffer<CullParams> params;

// Returns: 0 = outside, 1 = intersecting, 2 = fully inside all 5 frustum planes.
uint classifyAabb(float3 bmin, float3 bmax)
{
    float3 c = 0.5 * (bmin + bmax);
    float3 e = 0.5 * (bmax - bmin);
    uint all_in = 1u;
    [unroll]
    for (uint i = 0u; i < 5u; i++)
    {
        float4 pl = params.planes[i];
        float s = dot(c, pl.xyz) + pl.w;
        float r = dot(e, abs(pl.xyz));
        if (s + r < 0.0) return 0u;
        if (s - r < 0.0) all_in = 0u;
    }
    return all_in != 0u ? 2u : 1u;
}

bool sphereInFrustum(float3 center, float radius)
{
    [unroll]
    for (uint i = 0u; i < 5u; i++)
    {
        float4 pl = params.planes[i];
        if (dot(center, pl.xyz) + pl.w + radius < 0.0) return false;
    }
    return true;
}

// Equivalent 1080p-normalized projected diameter (geometric mean of projected height & width).
float projectedPx1080(float height, float xy_diam, float depth)
{
    float up_z = abs(params.up.z);
    float up_xy = length(params.up.xy);
    float rt_z = abs(params.right.z);
    float rt_xy = length(params.right.xy);
    float proj_h = (up_z * height + up_xy * xy_diam) * params.proj_y_1080;
    float proj_w = (rt_z * height + rt_xy * xy_diam) * params.proj_x_1080;
    return sqrt(max(proj_h * proj_w, 0.0)) / max(depth, params.z_near);
}

#if MODE == 0
StructuredBuffer<DrawIndexedCmd> init_mesh_cmds;
StructuredBuffer<DrawBoxCmd> init_box_cmds;
RWStructuredBuffer<DrawIndexedCmd> mesh_cmds;
RWStructuredBuffer<DrawBoxCmd> box_cmds;
RWStructuredBuffer<uint> batch_counts;
RWStructuredBuffer<uint> dispatch_args;
RWStructuredBuffer<uint> far_cell_count;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull_reset(uint3 dtid : SV_DispatchThreadID)
{
    uint tid = dtid.x;
    if (tid == 0u)
    {
        dispatch_args[0] = 0u;
        dispatch_args[1] = 1u;
        dispatch_args[2] = 1u;
        far_cell_count[0] = 0u;
    }
    if (tid < params.batch_count)
    {
        batch_counts[tid] = 0u;
    }
    if (tid < params.mesh_cmd_count)
    {
        mesh_cmds[tid] = init_mesh_cmds[tid];
    }
    if (tid < params.box_cmd_count)
    {
        box_cmds[tid] = init_box_cmds[tid];
    }
}
#endif

#if MODE == 1
StructuredBuffer<ParentCluster> parents;
StructuredBuffer<CellHeader> cells;
StructuredBuffer<CellMeta> cell_meta;
RWStructuredBuffer<WorkItem> work_items;
RWStructuredBuffer<uint> dispatch_args;
RWStructuredBuffer<FarCellEmit> far_cells;
RWStructuredBuffer<uint> far_cell_count;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull_cells(uint3 dtid : SV_DispatchThreadID)
{
    uint cell_idx = dtid.x;
    if (cell_idx >= params.cell_count) return;

    CellMeta meta = cell_meta[cell_idx];
    ParentCluster parent = parents[meta.parent_idx];
    if (classifyAabb(parent.bounds_min, parent.bounds_max) == 0u) return;

    CellHeader cell = cells[cell_idx];
    if (cell.instance_count == 0u) return;

    uint vis = classifyAabb(cell.bounds_min, cell.bounds_max);
    if (vis == 0u) return;

    float3 c = 0.5 * (cell.bounds_min + cell.bounds_max);
    float3 e = 0.5 * (cell.bounds_max - cell.bounds_min);
#ifdef HIDDEN_QUERY
    // Keep cells that can hand off to a different representation.
    if ((meta.flags & CELL_HAS_VOXELS) == 0u && hiddenBox(c, e, 1u, 1u)) return;
#endif
    float min_d = max(dot(c - params.eye, params.forward) - dot(e, abs(params.forward)), params.z_near);
    float max_px = projectedPx1080(meta.max_height, meta.max_xy_diam, min_d);

    if ((meta.flags & CELL_SMALL_FADE) != 0u)
    {
        if (max_px < params.small_fade_lo) return;
    }
    else
    {
        if (max_px < params.large_cull_px) return;
    }

    // Far-cell micro-voxel handoff hook (foliage_voxel.slang).
    if ((meta.flags & CELL_HAS_VOXELS) != 0u && max_px < params.voxel_hi_px)
    {
        uint fslot;
        InterlockedAdd(far_cell_count[0], 1u, fslot);
        if (fslot < params.far_cell_cap)
        {
            FarCellEmit fc;
            fc.cell_idx = cell_idx;
            fc.batch_idx = meta.batch_idx;
            fc.blend = saturate((params.voxel_hi_px - max_px) / max(params.voxel_hi_px - params.voxel_lo_px, 1e-4));
            fc._pad = 0u;
            far_cells[fslot] = fc;
        }
        if (max_px < params.voxel_lo_px) return;
    }

    uint chunks = (cell.instance_count + CHUNK_SIZE - 1u) / CHUNK_SIZE;
    uint base_work;
    InterlockedAdd(dispatch_args[0], chunks, base_work);
    uint fully_inside = vis == 2u ? 1u : 0u;
    for (uint k = 0u; k < chunks; k++)
    {
        uint slot = base_work + k;
        if (slot >= params.work_item_cap) break;
        uint offset = k * CHUNK_SIZE;
        WorkItem w;
        w.cell_idx = cell_idx;
        w.first_inst = cell.first_instance + offset;
        w.inst_count = min(CHUNK_SIZE, cell.instance_count - offset);
        w.fully_inside = fully_inside;
        work_items[slot] = w;
    }
}
#endif

#if MODE == 2
StructuredBuffer<WorkItem> work_items;
StructuredBuffer<CellMeta> cell_meta;
StructuredBuffer<BatchMeta> batches;
StructuredBuffer<InstanceCull> instances;
StructuredBuffer<PieceNow> now;
RWStructuredBuffer<uint> batch_counts;
RWStructuredBuffer<uint> visible_rows;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull_instances(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint work_idx = gid.x;
    if (work_idx >= params.work_item_cap) return;

    WorkItem w = work_items[work_idx];
    CellMeta meta = cell_meta[w.cell_idx];
    BatchMeta batch = batches[meta.batch_idx];
    bool is_small = (meta.flags & CELL_SMALL_FADE) != 0u;
    uint rounded = (w.inst_count + 63u) & ~63u;

    for (uint i = gtid.x; i < rounded; i += 64u)
    {
        bool alive = false;
        uint inst_row = 0u;
        if (i < w.inst_count)
        {
            InstanceCull inst = instances[w.first_inst + i];
            inst_row = inst.row;
            PieceNow n = now[inst_row];
            if (!any(n.size <= 0.0))
            {
                bool in_frust = (w.fully_inside != 0u) || sphereInFrustum(inst.center, inst.radius);
                if (in_frust
#ifdef HIDDEN_QUERY
                    && !hiddenBox(inst.center, float3(inst.radius), 2u, 1u)
#endif
                )
                {
                    float d = max(dot(inst.center - params.eye, params.forward) - inst.radius, params.z_near);
                    float px = projectedPx1080(inst.height, inst.xy_diam, d);
                    if (is_small)
                    {
                        if (px >= params.small_fade_hi)
                        {
                            alive = true;
                        }
                        else if (px > params.small_fade_lo)
                        {
                            float t = saturate((px - params.small_fade_lo) / max(params.small_fade_hi - params.small_fade_lo, 1e-4));
                            float keep = t * t * (3.0 - 2.0 * t);
                            float h = float(inst.hash & 0xffffu) * (1.0 / 65536.0);
                            alive = (h < keep);
                        }
                    }
                    else
                    {
                        alive = (px >= params.large_cull_px);
                    }
                }
            }
        }

        uint wave_cnt = WaveActiveCountBits(alive);
        if (wave_cnt > 0u)
        {
            uint base = 0u;
            if (WaveIsFirstLane())
            {
                InterlockedAdd(batch_counts[meta.batch_idx], wave_cnt, base);
            }
            base = WaveReadLaneFirst(base);
            uint slot = base + WavePrefixCountBits(alive);
            if (alive)
            {
                visible_rows[batch.base_offset + slot] = inst_row;
            }
        }
    }
}
#endif

#if MODE == 3
StructuredBuffer<BatchMeta> batches;
StructuredBuffer<uint> batch_counts;
RWStructuredBuffer<DrawIndexedCmd> mesh_cmds;
RWStructuredBuffer<DrawBoxCmd> box_cmds;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull_finalize(uint3 dtid : SV_DispatchThreadID)
{
    uint b = dtid.x;
    if (b >= params.batch_count) return;
    uint c = batch_counts[b];
    BatchMeta meta = batches[b];
    if (meta.solid_cmd_idx != NO_CMD)
    {
        mesh_cmds[meta.solid_cmd_idx].instanceCount = c;
    }
    if (meta.cutout_cmd_idx != NO_CMD)
    {
        mesh_cmds[meta.cutout_cmd_idx].instanceCount = c;
    }
    if (meta.box_cmd_idx != NO_CMD)
    {
        box_cmds[meta.box_cmd_idx].instanceCount = c;
    }
}
#endif
