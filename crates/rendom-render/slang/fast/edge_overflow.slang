struct Params
{
    uint tiles_x;
    uint tiles_y;
    uint tile_count;
    uint block_count;
};
ConstantBuffer<Params> params;

#if MODE == 0
RWStructuredBuffer<uint> edge_counter;
RWStructuredBuffer<uint> dispatch_args;

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    // A fitting list is ready as-is. On overflow, replay rebuilds its counters.
    bool overflow = edge_counter[1] != 0u;
    if (overflow)
    {
        edge_counter[0] = 0u;
        edge_counter[1] = 0u;
        edge_counter[2] = 0u;
        edge_counter[3] = 0u;
    }
    dispatch_args[0] = overflow ? params.block_count : 0u;
    dispatch_args[1] = 1u;
    dispatch_args[2] = 1u;
    dispatch_args[3] = overflow ? 1u : 0u;
    dispatch_args[4] = 1u;
    dispatch_args[5] = 1u;
    dispatch_args[6] = overflow ? params.tiles_x : 0u;
    dispatch_args[7] = params.tiles_y;
    dispatch_args[8] = 1u;
}
#endif

#if MODE == 1
RWStructuredBuffer<uint> tiles;
RWStructuredBuffer<uint> blocks;
groupshared uint scan[256];

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint lane = gtid.x;
    uint count = id.x < params.tile_count ? tiles[id.x] : 0u;
    scan[lane] = count;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1u; step < 256u; step *= 2u)
    {
        uint add = lane >= step ? scan[lane - step] : 0u;
        GroupMemoryBarrierWithGroupSync();
        scan[lane] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    if (id.x < params.tile_count) tiles[id.x] = scan[lane] - count;
    if (lane == 255u) blocks[gid.x] = scan[lane];
}
#endif

#if MODE == 2
RWStructuredBuffer<uint> blocks;

[shader("compute")] [numthreads(1, 1, 1)]
void main()
{
    uint offset = 0u;
    for (uint block = 0u; block < params.block_count; block++)
    {
        uint count = blocks[block];
        blocks[block] = offset;
        offset += count;
    }
}
#endif
