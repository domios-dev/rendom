// The instance record and its shape lookup belong to the shader target.
#include "rendom/shape_ref.slang"

struct RayInstance
{
    float4 row0;
    float4 row1;
    float4 row2;
    uint id_and_mask;
    uint object_and_flags;
    uint64_t address;
};

enum InstanceOpacity
{
    FromShape = 0,
    Opaque = 4,
    NonOpaque = 8,
};

StructuredBuffer<uint64_t> shape_table;

void place_instance(RWStructuredBuffer<RayInstance> instances, uint index,
                    float3 x, float3 y, float3 z, float3 place,
                    ShapeRef shape, uint id, uint mask, uint object, InstanceOpacity opacity)
{
    RayInstance instance;
    instance.row0 = float4(x.x, y.x, z.x, place.x);
    instance.row1 = float4(x.y, y.y, z.y, place.y);
    instance.row2 = float4(x.z, y.z, z.z, place.z);
    instance.id_and_mask = (id & 0xFFFFFFu) | (mask << 24);
    instance.object_and_flags = object | (uint(opacity) << 24);
    instance.address = shape_table[uint(shape)];
    instances[index] = instance;
}
