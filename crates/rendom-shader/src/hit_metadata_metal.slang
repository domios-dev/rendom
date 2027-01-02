// Each placement pass writes the object table in its scene's instance order.
StructuredBuffer<uint> flying_instance_objects;
StructuredBuffer<uint> landed_instance_objects;
StructuredBuffer<uint> unlit_instance_objects;

uint instanceObjectInScene(uint ordinal, uint kind)
{
    if (kind == 0u) return flying_instance_objects[ordinal];
    if (kind == 1u) return landed_instance_objects[ordinal];
    return unlit_instance_objects[ordinal];
}

#define candidateObjectInScene(q, kind) instanceObjectInScene((q).CandidateInstanceIndex(), (kind))
#define committedObjectInScene(q, kind) instanceObjectInScene((q).CommittedInstanceIndex(), (kind))
// Shaders with one scene use its ordinal table in the flying slot.
#define candidateObject(q) candidateObjectInScene(q, 0u)
#define committedObject(q) committedObjectInScene(q, 0u)
