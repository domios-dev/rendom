// Rows of the piece table that belong together: the flying or the landed ones of one object.
module ranges;

public struct RowRange
{
    public uint start;      // rows in all ranges before this one
    public uint first_row;
    public uint rows;
    public uint object;     // number of the object in the world
    public uint seen;       // bits of the rays that meet it: 1 camera, 2 mirror, 4 shadow
};

// The last range whose `start` (or, by row, whose `first_row`) is not above `value`.
public uint findRange(StructuredBuffer<RowRange> ranges, uint count, uint value, bool by_row)
{
    uint low = 0, high = count;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        uint key = by_row ? ranges[middle].first_row : ranges[middle].start;
        if (key <= value) low = middle; else high = middle;
    }
    return low;
}
