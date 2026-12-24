// One entry of a top level ray structure, as the hardware reads it: 64 bytes.
// Fill a RWStructuredBuffer<Instance> in a pass and hand it to `build_tlas`.
struct Instance
{
    float4 row0;          // object to world, three rows; the fourth column is the place
    float4 row1;
    float4 row2;
    uint idAndMask;       // 24 bits InstanceID(), 8 bits mask
    uint offsetAndFlags;  // 24 bits unused here, 8 bits flags
    uint64_t shape;       // address of the bottom level structure
};

static const uint INSTANCE_OPAQUE = 4;          // no any-hit work: the fastest kind
static const uint INSTANCE_BOTH_SIDES = 1;      // no culling of back faces

/// x, y, z: where the axes of the shape go (length = size). place: where its origin goes.
Instance makeInstance(float3 x, float3 y, float3 z, float3 place, uint id, uint64_t shape, uint mask = 255, uint flags = INSTANCE_OPAQUE)
{
    Instance i;
    i.row0 = float4(x.x, y.x, z.x, place.x);
    i.row1 = float4(x.y, y.y, z.y, place.y);
    i.row2 = float4(x.z, y.z, z.z, place.z);
    i.idAndMask = (id & 0xFFFFFFu) | (mask << 24);
    i.offsetAndFlags = flags << 24;
    i.shape = shape;
    return i;
}
