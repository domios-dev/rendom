// Prepares VkDispatchIndirectCommand entries from edge_counter[0..3] for edge shade and per-family edge surfaces.
struct EdgeIndirectParams
{
    uint max_edges;
    uint surface_count;
    uint _pad0;
    uint _pad1;
    uint4 surface_families[16];
};
ConstantBuffer<EdgeIndirectParams> eparams;
StructuredBuffer<uint> edge_counter;
RWStructuredBuffer<uint> edge_indirect; // slot 0 = fast shade edge; slots 1..1+surface_count = per-family edge surface

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    uint count = min(edge_counter[0], eparams.max_edges);
    uint groups = (count + 63u) / 64u;
    edge_indirect[0] = groups;
    edge_indirect[1] = 1u;
    edge_indirect[2] = 1u;
    uint lo = edge_counter[2];
    uint hi = edge_counter[3];
    for (uint s = 0u; s < eparams.surface_count; s++)
    {
        uint fam = eparams.surface_families[s >> 2u][s & 3u];
        uint b = min(fam, 63u);
        uint word = b < 32u ? lo : hi;
        bool active = groups > 0u && (word & (1u << (b & 31u))) != 0u;
        uint base = (s + 1u) * 3u;
        edge_indirect[base + 0u] = active ? groups : 0u;
        edge_indirect[base + 1u] = 1u;
        edge_indirect[base + 2u] = 1u;
    }
}
