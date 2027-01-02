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
    if (lane < 16)
    {
        uint at = lane * 4;
        tile_depth[at] = min(min(tile_depth[at], tile_depth[at + 1]),
                             min(tile_depth[at + 2], tile_depth[at + 3]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4)
    {
        uint at = lane * 16;
        tile_depth[at] = min(min(tile_depth[at], tile_depth[at + 4]),
                             min(tile_depth[at + 8], tile_depth[at + 12]));
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
        pyramid[tile.y * reduce.tiles_x + tile.x] =
            min(min(tile_depth[0], tile_depth[16]), min(tile_depth[32], tile_depth[48]));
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

float4 hiddenPixelBounds(float2 lo_ndc, float2 hi_ndc, uint2 size)
{
    float2 half_size = 0.5 * float2(size);
    return float4((float2(lo_ndc.x, -hi_ndc.y) + 1.0) * half_size - 1.0,
                  (float2(hi_ndc.x, -lo_ndc.y) + 1.0) * half_size + 1.0);
}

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

#ifdef HIDDEN_DIAGNOSTICS
RWStructuredBuffer<uint> hidden_diagnostics;

void countHidden(float2 lo_px, float2 hi_px, uint kind, uint count)
{
    InterlockedAdd(hidden_diagnostics[kind], count);
    // Mark the projected bounds in a small screen-space grid shared by all camera cullers.
    const uint2 tile_size = uint2(64, 36);
    float2 scale = float2(tile_size) / float2(hidden_camera.size);
    uint2 lo = uint2(clamp(lo_px * scale, 0.0, float2(tile_size - 1u)));
    uint2 hi = uint2(clamp(hi_px * scale, 0.0, float2(tile_size - 1u)));
    for (uint y = lo.y; y <= hi.y; ++y)
        for (uint x = lo.x; x <= hi.x; ++x)
            InterlockedOr(hidden_diagnostics[4u + y * tile_size.x + x], 1u << kind);
}
#endif

float largestComponent(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

float depthRoundoff(float row_extent)
{
    // Raster rounds row + rotated corner before subtracting eye; the query subtracts eye first and adds the projected extents.
    // Bound the adds and three-term dots of both paths by 32u and the two quaternion evaluations by 96u, with u = 2^-24.
    return (128.0 / 16777216.0) * (largestComponent(abs(hidden_camera.eye)) + row_extent);
}

bool hiddenRect(float2 lo_ndc, float2 hi_ndc, float nearest, float roundoff, uint kind, uint count)
{
    float safe_nearest = nearest - roundoff;
    if (safe_nearest <= hidden_camera.near_z) return false;
    // Both the numerator and the denominator of view_xy / view_z can move by roundoff.
    float2 ratio = max(abs(lo_ndc), abs(hi_ndc));
    float2 pad = (1.0 + ratio) * (roundoff / safe_nearest);
    float2 shift = float2(hidden_camera.shift_x, hidden_camera.shift_y);
    float2 proj = float2(hidden_camera.inv_half_x, hidden_camera.inv_half_y);
    lo_ndc = (lo_ndc - pad - shift) * proj;
    hi_ndc = (hi_ndc + pad - shift) * proj;

    float4 bounds = hiddenPixelBounds(lo_ndc, hi_ndc, hidden_camera.size);
    float2 lo_px = bounds.xy;
    float2 hi_px = bounds.zw;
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
    bool occluded = hidden_camera.near_z / safe_nearest + 2.0e-6 < depth;
#ifdef HIDDEN_DIAGNOSTICS
    if (occluded) countHidden(lo_px, hi_px, kind, count);
#endif
    return occluded;
}
bool hiddenBox(float3 center, float3 half_extent, float row_extent, uint kind, uint count)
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
    float scale = max(row_extent, largestComponent(abs(center))) + dot(half_extent, float3(1.0));
    return hiddenRect(lo_ndc, hi_ndc, nearest, depthRoundoff(scale), kind, count);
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

float3 viewAxes(float3 v)
{
    return float3(dot(v, hidden_camera.right), dot(v, hidden_camera.up), dot(v, hidden_camera.forward));
}

bool hiddenMesh(PieceRest rest_piece, PieceNow pose, uint count)
{
    float3 half_size = pose.size * 0.5;
    if (any(half_size <= 0.0) || hidden_camera.levels == 0) return false;

    float3 middle = pieceMiddle(rest_piece, pose);
    float3 center = viewAxes(middle - hidden_camera.eye);
    float3 x = viewAxes(rotate(pose.turn, float3(half_size.x, 0, 0)));
    float3 y = viewAxes(rotate(pose.turn, float3(0, half_size.y, 0)));
    float3 z = viewAxes(rotate(pose.turn, float3(0, 0, half_size.z)));
    float nearest = center.z - (abs(x.z) + abs(y.z) + abs(z.z));
    if (nearest <= hidden_camera.near_z) return false;

    // Project the actual posed box corners. When the box is in front of the
    // near plane, each screen-axis extremum is attained at a corner.
    float2 lo = float2(1e30);
    float2 hi = float2(-1e30);
    [unroll]
    for (uint corner = 0u; corner < 8u; ++corner)
    {
        float3 v = center + ((corner & 1u) != 0u ? x : -x)
                          + ((corner & 2u) != 0u ? y : -y)
                          + ((corner & 4u) != 0u ? z : -z);
        float2 p = v.xy / v.z;
        lo = min(lo, p);
        hi = max(hi, p);
    }
    float scale = largestComponent(max(abs(pose.place), abs(middle))) + dot(half_size, float3(1.0));
    return hiddenRect(lo, hi, nearest, depthRoundoff(scale), 0u, count);
}


[shader("compute")]
[numthreads(64, 1, 1)]
void cull_meshes(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    MeshTest test = mesh_tests[group.x];
    if (lane == 0)
    {
        PieceNow pose = now[test.row];
        PieceRest original = rest[test.row];
        occluded = hiddenMesh(original, pose, test.command_count);
    }
    GroupMemoryBarrierWithGroupSync();
    if (occluded)
    {
        for (uint i = lane; i < test.command_count; i += 64u)
            commands[test.first_command + i].instance_count = 0u;
    }
}
#endif


#ifdef HIDDEN_VIEW
struct ViewSize { uint2 size; };
ConstantBuffer<ViewSize> view_size;
StructuredBuffer<uint> view_diagnostics;
RWStructuredBuffer<float3> picture;
RWStructuredBuffer<float3> colour;

[shader("compute")]
[numthreads(8, 8, 1)]
void show_hidden(uint3 pixel : SV_DispatchThreadID)
{
    if (any(pixel.xy >= view_size.size)) return;
    uint2 tile = pixel.xy * uint2(64, 36) / view_size.size;
    uint mask = view_diagnostics[4u + 64u * tile.y + tile.x];
    if (mask == 0u) return;

    float3 mark = 0.0;
    if ((mask & 1u) != 0u) mark += float3(1.0, 0.20, 0.05); // mesh draws
    if ((mask & 2u) != 0u) mark += float3(0.10, 0.60, 1.0); // copy cells
    if ((mask & 4u) != 0u) mark += float3(1.0, 0.86, 0.10); // individual copies
    if ((mask & 8u) != 0u) mark += float3(0.30, 1.0, 0.20); // foliage
    uint at = pixel.y * view_size.size.x + pixel.x;
    float3 srgb = saturate(lerp(picture[at], saturate(mark), 0.60));
    picture[at] = srgb;
    colour[at] = select(srgb > 0.04045, pow((srgb + 0.055) / 1.055, 2.4), srgb / 12.92);
}
#endif
