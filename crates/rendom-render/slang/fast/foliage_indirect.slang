// Converts per-bucket visible instance counts from `foliage_cull` into ready-to-execute
// `VkDrawIndexedIndirectCommand` (near/middle/shadow mesh parts) and `VkDrawIndirectCommand`
// (far fine voxels, horizon coarse voxels, octahedral impostors) with zero CPU readback.

struct DrawIndexedIndirect
{
    uint index_count;
    uint instance_count;
    uint first_index;
    int  vertex_offset;
    uint first_instance;
};

struct DrawDirectIndirect
{
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

struct IndirectEntry
{
    uint bucket_slot; // index into bucket_counts
    uint count;       // index_count (indexed) or vertex_count (direct)
    uint first;       // first_index (indexed) or first_vertex (direct)
    uint kind;        // 0 = indexed mesh part, 1 = direct voxel/impostor
};

struct IndirectParams
{
    uint entry_count;
    uint max_per_bucket;
    uint _pad0;
    uint _pad1;
};
[[vk::push_constant]] ConstantBuffer<IndirectParams> iparams;

StructuredBuffer<uint> bucket_counts;
StructuredBuffer<IndirectEntry> entries;
RWStructuredBuffer<DrawIndexedIndirect> indexed_cmds;
RWStructuredBuffer<DrawDirectIndirect> direct_cmds;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= iparams.entry_count) return;
    IndirectEntry e = entries[i];
    uint inst_count = min(bucket_counts[e.bucket_slot], iparams.max_per_bucket);
    if (e.kind == 0u)
    {
        DrawIndexedIndirect cmd = { e.count, inst_count, e.first, 0, 0u };
        indexed_cmds[i] = cmd;
    }
    else
    {
        DrawDirectIndirect cmd = { e.count, inst_count, e.first, 0u };
        direct_cmds[i] = cmd;
    }
}
