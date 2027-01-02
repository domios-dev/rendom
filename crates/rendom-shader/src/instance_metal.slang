// The backend supplies one native shape index per logical shape reference.
#include "rendom/shape_ref.slang"

struct RayInstance
{
    float transform[12];
    uint options;
    uint mask;
    uint intersection_table_offset;
    uint acceleration_structure_index;
    uint user_id;
};

enum InstanceOpacity
{
    FromShape = 0,
    Opaque = 4,
    NonOpaque = 8,
};

StructuredBuffer<uint> shape_table;
RWStructuredBuffer<uint> instance_objects;

void place_instance(RWStructuredBuffer<RayInstance> instances, uint index,
                    float3 x, float3 y, float3 z, float3 place,
                    ShapeRef shape, uint id, uint mask, uint object, InstanceOpacity opacity)
{
    // The builder reserves native shape index zero for an inert descriptor.
    bool present = shape != 0 && mask != 0;
    if (!present)
    {
        x = float3(1, 0, 0);
        y = float3(0, 1, 0);
        z = float3(0, 0, 1);
        place = float3(0);
    }
    RayInstance instance;
    instance.transform = { x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z, place.x, place.y, place.z };
    instance.options = present ? uint(opacity) : 0;
    instance.mask = present ? mask : 0;
    instance.intersection_table_offset = 0;
    instance.acceleration_structure_index = present ? shape_table[uint(shape)] : 0;
    instance.user_id = present ? id : 0;
    instances[index] = instance;
    instance_objects[index] = present ? object : 0;
}
