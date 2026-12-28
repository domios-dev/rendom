// Four cumulative shadow fractions per quarter-resolution camera ray. Keeping the
// prefix lets even a silhouette inside a mixed tile stop at its own depth.
struct ShaftColumn
{
    float4 blocked;
    uint4 range; // fog interval, representative depth with a layer bit, and receiver ID
};

static const uint SHAFT_NEAR = 1u << 31u;

uint shaft_owner(float hit_dist, uint object, float far)
{
    return hit_dist < 0.0 || hit_dist >= far ? 0u : object;
}

uint2 shaft_size() { return (frame.size + 3u) / 4u; }

float shaft_depth(ShaftColumn column) { return asfloat(column.range.z & ~SHAFT_NEAR); }
bool shaft_has_near(ShaftColumn column) { return (column.range.z & SHAFT_NEAR) != 0u; }

ShaftColumn shaftForStore(ShaftColumn column)
{
    if (all(isfinite(column.blocked)) && all(isfinite(asfloat(column.range.xy))) && isfinite(shaft_depth(column)))
        return column;
    ShaftColumn empty = {};
    return empty;
}

float shaft_at(ShaftColumn column, float depth)
{
    float span = asfloat(column.range.y) - asfloat(column.range.x);
    float x = 4.0 * sqrt(saturate((depth - asfloat(column.range.x)) / max(span, 1e-6)));
    uint i = min(uint(x), 3u);
    if (depth <= asfloat(column.range.x) || span <= 0.0) return 0.0;
    float before = column.blocked[max(i, 1u) - 1u];
    return lerp(before, column.blocked[i], x - float(i));
}

float shaft_depth_weight(float a, float b)
{
    float d = (a - b) / (0.25 + 0.08 * min(a, b));
    return 1.0 / (1.0 + d * d);
}

// Object matching keeps a narrow receiver from inheriting shadowed air
// sampled on a different camera ray that ends on the wall behind it.
float shaft_receiver_weight(ShaftColumn column, float depth, uint owner)
{
    if (column.range.w != owner) return 0.0;
    float difference = abs(depth - shaft_depth(column));
    float tolerance = 0.10 + 0.035 * min(depth, shaft_depth(column));
    return 1.0 - smoothstep(tolerance, 2.0 * tolerance, difference);
}

ShaftColumn shaft_column_at(StructuredBuffer<ShaftColumn> columns, uint at, uint count, float depth, uint owner)
{
    ShaftColumn far = columns[at];
    if (shaft_has_near(far))
    {
        ShaftColumn near = columns[at + count];
        if (shaft_receiver_weight(near, depth, owner) > shaft_receiver_weight(far, depth, owner))
            return near;
    }
    return far;
}
