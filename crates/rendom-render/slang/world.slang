// What a ray can meet: pieces in the ray structure, planes, and the film's distance field.
// Shared by trace.slang and shadow.slang; the only place that knows all three.
import film;
import hit;
import piece;
#if FIELD
#include "film_distance.slang"
#endif

static const uint PLANE = 0;
static const uint FIELD_BOX = 1;

// The box of a plane or of a part of the field at this moment.
struct Space
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint kind;
};

struct World
{
    FilmMoment moment;
    uint rays;
    uint spaces;
};

ConstantBuffer<World> world;
RaytracingAccelerationStructure scene;
StructuredBuffer<Space> spaces;

static const float EXACT = 0.0002;      // metres; a hit on a field may be 1 mm off
static const uint STEPS = 512;

// The nearest piece before `limit`, or `limit` itself.
float meetPiece(Ray ray, float limit, bool any, out uint row)
{
    RayDesc desc = { ray.from, 0.0, ray.way, limit };
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, any ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 255, desc);
    query.Proceed();
    row = NO_PIECE;
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return limit;
    row = query.CommittedInstanceID();
    return query.CommittedRayT();
}

// The flat top of the plane's box.
float meetPlane(Ray ray, float limit, Space plane)
{
    float3 from = rotateBack(plane.turn, ray.from - plane.middle);
    float3 way = rotateBack(plane.turn, ray.way);
    if (way.z == 0.0) return limit;
    float t = (0.5 * plane.size.z - from.z) / way.z;
    float2 place = from.xy + way.xy * t;
    return t > 0.0 && t < limit && all(abs(place) <= 0.5 * plane.size.xy) ? t : limit;
}

#if FIELD
// Walks through the field where it can be: inside the boxes of its objects, 1 cm wider.
float meetField(Ray ray, float limit)
{
    float near = limit, far = 0.0;
    for (uint i = 0; i < world.spaces; i++)
    {
        Space space = spaces[i];
        if (space.kind != FIELD_BOX || any(space.size <= 0.0)) continue;
        float3 from = rotateBack(space.turn, ray.from - space.middle);
        float3 way = rotateBack(space.turn, ray.way);
        way = select(abs(way) < 1e-9, float3(1e-9), way);
        float3 a = (-0.5 * space.size - 0.01 - from) / way, b = (0.5 * space.size + 0.01 - from) / way;
        float3 low = min(a, b), high = max(a, b);
        float enter = max(max(low.x, low.y), max(low.z, 0.0)), leave = min(high.x, min(high.y, high.z));
        if (enter > leave) continue;
        near = min(near, enter);
        far = max(far, leave);
    }
    far = min(far, limit);
    float t = near;
    for (uint step = 0; step < STEPS && t < far; step++)
    {
        float distance = film_distance(ray.from + ray.way * t, world.moment).distance;
        if (distance < EXACT) return t;
        t += distance;
    }
    return limit;
}

// Outward direction from four distances around the place.
float3 fieldNormal(float3 place)
{
    static const float STEP = 0.002;
    static const float3 CORNERS[4] = { float3(1, -1, -1), float3(-1, -1, 1), float3(-1, 1, -1), float3(1, 1, 1) };
    float3 sum = float3(0.0);
    for (uint i = 0; i < 4; i++) sum += CORNERS[i] * film_distance(place + STEP * CORNERS[i], world.moment).distance;
    return normalize(sum);
}
#endif
