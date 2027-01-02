// The visibility raster's vertex shaders provide the exact same sample depths.
#ifndef HIDDEN_QUERY
[shader("fragment")]
void depth_only() {}
#endif

// Reversed-Z means the farthest covered sample has the lowest depth.
#ifdef HIDDEN_REDUCE_BASE
Texture2DMS<float> occluder_depth;
RWStructuredBuffer<float> pyramid;
struct ReduceBase { uint2 size; uint tiles_x; uint pad; };
ConstantBuffer<ReduceBase> reduce;
groupshared float tile_depth[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void reduce_base(uint3 pixel : SV_DispatchThreadID, uint3 tile : SV_GroupID, uint lane : SV_GroupIndex)
{
    float farthest = 1.0;
    if (all(pixel.xy < reduce.size))
    {
        [unroll]
        for (int sample = 0; sample < 4; ++sample)
            farthest = min(farthest, occluder_depth.Load(int2(pixel.xy), sample));
    }
    tile_depth[lane] = farthest;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint step = 32; step != 0; step >>= 1)
    {
        if (lane < step)
            tile_depth[lane] = min(tile_depth[lane], tile_depth[lane + step]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
        pyramid[tile.y * reduce.tiles_x + tile.x] = tile_depth[0];
}
#endif

#ifdef HIDDEN_REDUCE_LEVEL
RWStructuredBuffer<float> pyramid;
struct ReduceLevel { uint2 src_size; uint2 dst_size; uint src_offset; uint dst_offset; uint2 pad; };
ConstantBuffer<ReduceLevel> reduce;

[shader("compute")]
[numthreads(8, 8, 1)]
void reduce_level(uint3 pixel : SV_DispatchThreadID)
{
    if (any(pixel.xy >= reduce.dst_size)) return;
    uint2 lo = pixel.xy * 2u;
    uint2 hi = min(lo + 1u, reduce.src_size - 1u);
    uint lower = reduce.src_offset + lo.y * reduce.src_size.x;
    uint upper = reduce.src_offset + hi.y * reduce.src_size.x;
    float farthest = min(min(pyramid[lower + lo.x], pyramid[lower + hi.x]),
                         min(pyramid[upper + lo.x], pyramid[upper + hi.x]));
    pyramid[reduce.dst_offset + pixel.y * reduce.dst_size.x + pixel.x] = farthest;
}
#endif

#ifdef HIDDEN_QUERY
struct HiddenCamera
{
    float3 eye;
    float near_z;
    float3 forward;
    float inv_half_x;
    float3 right;
    float inv_half_y;
    float3 up;
    float shift_x;
    float shift_y;
    uint2 size;
    uint levels;
    uint4 offsets[4];
};
ConstantBuffer<HiddenCamera> hidden_camera;
StructuredBuffer<float> hidden_depth;

bool hiddenBox(float3 center, float3 half_extent)
{
    float3 rel = center - hidden_camera.eye;
    float3 radii = float3(dot(abs(hidden_camera.right), half_extent),
                         dot(abs(hidden_camera.up), half_extent),
                         dot(abs(hidden_camera.forward), half_extent));
    float center_z = dot(rel, hidden_camera.forward);
    float nearest = center_z - radii.z;
    if (nearest <= hidden_camera.near_z || hidden_camera.levels == 0) return false;
    float farthest = center_z + radii.z;
    float2 center_xy = float2(dot(rel, hidden_camera.right), dot(rel, hidden_camera.up));
    float2 low_xy = center_xy - radii.xy;
    float2 high_xy = center_xy + radii.xy;
    float2 lo_ndc = min(low_xy / nearest, low_xy / farthest);
    float2 hi_ndc = max(high_xy / nearest, high_xy / farthest);
    float2 shift = float2(hidden_camera.shift_x, hidden_camera.shift_y);
    float2 proj = float2(hidden_camera.inv_half_x, hidden_camera.inv_half_y);
    lo_ndc = (lo_ndc - shift) * proj;
    hi_ndc = (hi_ndc - shift) * proj;

    float2 lo_px = (float2(lo_ndc.x, -hi_ndc.y) + 1.0) * (0.5 * float2(hidden_camera.size)) - 1.0;
    float2 hi_px = (float2(hi_ndc.x, -lo_ndc.y) + 1.0) * (0.5 * float2(hidden_camera.size)) + 1.0;
    float2 limit = float2(hidden_camera.size - 1u);
    uint2 lower = uint2(clamp(lo_px, 0.0, limit)) >> 3u;
    uint2 upper = uint2(clamp(hi_px, 0.0, limit)) >> 3u;
    uint2 span = upper - lower;
    uint level = min(uint(firstbithigh(max(1u, max(span.x, span.y)))), hidden_camera.levels - 1u);
    if (any((upper >> level) - (lower >> level) > 1u)) ++level;
    lower >>= level;
    upper >>= level;
    uint row_width = ((hidden_camera.size.x + 7u) / 8u + (1u << level) - 1u) >> level;
    uint offset = hidden_camera.offsets[level / 4u][level % 4u];
    uint lo_row = offset + lower.y * row_width;
    uint hi_row = offset + upper.y * row_width;
    float depth = min(min(hidden_depth[lo_row + lower.x], hidden_depth[lo_row + upper.x]),
                      min(hidden_depth[hi_row + lower.x], hidden_depth[hi_row + upper.x]));
    return hidden_camera.near_z / nearest + 2.0e-6 < depth;
}
#endif

#ifdef HIDDEN_MESHES
import piece;

struct MeshTest
{
    uint row;
    uint first_command;
    uint command_count;
    uint pad;
};

struct IndexedCommand
{
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

StructuredBuffer<MeshTest> mesh_tests;
StructuredBuffer<PieceRest> rest;
StructuredBuffer<PieceNow> now;
RWStructuredBuffer<IndexedCommand> commands;
groupshared bool occluded;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull_meshes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    MeshTest test = mesh_tests[group.x];
    if (lane == 0)
    {
        PieceNow pose = now[test.row];
        PieceRest original = rest[test.row];
        float3 size = pose.size * 0.5;
        float3 half_extent =
              abs(rotate(pose.turn, float3(size.x, 0, 0)))
            + abs(rotate(pose.turn, float3(0, size.y, 0)))
            + abs(rotate(pose.turn, float3(0, 0, size.z)));
        occluded = all(size > 0.0) && hiddenBox(pieceMiddle(original, pose), half_extent);
    }
    GroupMemoryBarrierWithGroupSync();
    if (occluded)
    {
        for (uint i = lane; i < test.command_count; i += 64u)
            commands[test.first_command + i].instance_count = 0u;
    }
}
#endif
