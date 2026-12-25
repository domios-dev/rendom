// A layer of numbers out of a file, as a shape sees it: `my.sheet.at(uv)`.
#ifndef RENDOM_KIT_NUMBERS
#define RENDOM_KIT_NUMBERS

public struct NumbersRest
{
    public uint2 count;         // cells of the grid, across and down
    public uint first;          // of its cells in `cells`
    public float wide;          // metres that uv.x from 0 to 1 covers, for words; 1 for every other file
    public float4 part;         // what uv from 0 to 1 covers: left, bottom, right, top, as shares of the grid
};

public struct Numbers
{
    public NumbersRest rest;
    public StructuredBuffer<float4> cells;      // rows from the top

    // Its four numbers at a place, evenly between the middles of the cells: (0, 0) is the lower left corner, (1, 1) the
    // upper right one. Beyond the grid its border goes on. A file with fewer channels has 0 in the others.
    public float4 at(float2 uv)
    {
        float2 share = rest.part.xy + uv * (rest.part.zw - rest.part.xy), most = float2(rest.count) - 1.0;
        float2 u = clamp(float2(share.x, 1.0 - share.y) * float2(rest.count) - 0.5, float2(0.0), most);
        uint2 a = uint2(u), b = min(a + 1, rest.count - 1);
        float2 f = u - float2(a);
        float4 upper = lerp(cell(a.x, a.y), cell(b.x, a.y), f.x), lower = lerp(cell(a.x, b.y), cell(b.x, b.y), f.x);
        return lerp(upper, lower, f.y);
    }

    public float4 cell(uint x, uint y) { return cells[rest.first + y * rest.count.x + x]; }
};
#endif
