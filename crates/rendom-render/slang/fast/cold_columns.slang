// Cold-layer optical depth and density-weighted lighting over the part of a
// camera ray that intersects the terrain fog envelope.
struct ColdColumn
{
    float4 slab; // first point, last point, representative receiver depth, optical depth
    float4 optical; // density-weighted lighting in x
};

uint2 cold_size() { return (frame.size + 3u) / 4u; }

float2 cold_prefix(ColdColumn column, float depth)
{
    float fraction = saturate((depth - column.slab.x) / max(column.slab.y - column.slab.x, 1e-6));
    return fraction * float2(column.slab.w, column.optical.x);
}
