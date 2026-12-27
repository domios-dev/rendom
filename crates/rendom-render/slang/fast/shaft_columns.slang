// Four cumulative integrals per quarter-resolution camera ray. Keeping the
// prefix lets even a silhouette inside a mixed tile stop at its own depth.
struct ShaftColumn
{
    float4 blocked;
    float4 range; // fog interval, representative depth, and the optional foreground depth
};

uint2 shaft_size() { return (frame.size + 3u) / 4u; }

float shaft_at(ShaftColumn column, float depth)
{
    float span = column.range.y - column.range.x;
    float x = 4.0 * sqrt(saturate((depth - column.range.x) / max(span, 1e-6)));
    uint i = min(uint(x), 3u);
    float before = i == 0u ? 0.0 : column.blocked[max(i, 1u) - 1u];
    return lerp(before, column.blocked[i], x - float(i));
}

float shaft_depth_weight(float a, float b)
{
    float d = (a - b) / (0.25 + 0.08 * min(a, b));
    return 1.0 / (1.0 + d * d);
}

ShaftColumn shaft_column_at(StructuredBuffer<ShaftColumn> columns, uint at, uint count, float depth)
{
    ShaftColumn far = columns[at];
    if (abs(depth - far.range.w) < abs(depth - far.range.z))
        return columns[at + count];
    return far;
}
