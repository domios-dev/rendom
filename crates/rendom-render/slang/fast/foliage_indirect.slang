// Scans visible counts in source chunk order and writes ready-to-execute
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
    uint species_count;
    uint max_per_bucket;
    uint _pad0;
    uint _pad1;
};
RENDOM_PUSH_CONSTANT ConstantBuffer<IndirectParams> iparams;

struct BucketRange
{
    uint first_chunk;
    uint end_chunk;
    uint first_entry;
    uint end_entry;
};

static const uint BUCKETS = 5u;
StructuredBuffer<BucketRange> bucket_ranges;
StructuredBuffer<uint> chunk_counts;
RWStructuredBuffer<uint> chunk_offsets;
StructuredBuffer<uint> entry_order;
StructuredBuffer<IndirectEntry> entries;
RWStructuredBuffer<DrawIndexedIndirect> indexed_cmds;
RWStructuredBuffer<DrawDirectIndirect> direct_cmds;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x;
    if (slot >= iparams.species_count * BUCKETS) return;
    BucketRange range = bucket_ranges[slot];
    uint bucket = slot < iparams.species_count * 4u ? slot % 4u : 4u;
    uint count = 0u;
    for (uint chunk = range.first_chunk; chunk < range.end_chunk; ++chunk)
    {
        uint index = chunk * BUCKETS + bucket;
        chunk_offsets[index] = count;
        count += chunk_counts[index];
    }

    uint inst_count = min(count, iparams.max_per_bucket);
    for (uint at = range.first_entry; at < range.end_entry; ++at)
    {
        uint i = entry_order[at];
        IndirectEntry e = entries[i];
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
}
