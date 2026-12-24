// Where a ray that leaves a hit has to start, so that it does not meet the same surface again.
module start;
import hit;

// `way` is the direction of the new ray. A hit lies at most 0.25 mm beside the true surface.
public float3 leaveHit(Hit hit, float3 way)
{
    float3 size = abs(hit.place);
    float gap = 5e-4 + 2e-6 * max(size.x, max(size.y, size.z));
    return hit.place + hit.normal * (dot(hit.normal, way) < 0.0 ? -gap : gap);
}
