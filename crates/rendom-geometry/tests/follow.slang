// Goes on through every surface that was met: the next ray of the same line.
import hit;
StructuredBuffer<Hit> hits;
RWStructuredBuffer<Ray> rays;

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint count, stride;
    rays.GetDimensions(count, stride);
    if (id.x >= count) return;
    // the same line goes on exactly where the hit was
    Ray ray = rays[id.x];
    Hit hit = hits[id.x];
    if (ray.farthest <= 0.0) return;
    if (hit.distance < 0.0) ray.farthest = 0.0;
    else
    {
        ray.from = hit.place;
        ray.travelled += hit.distance;
    }
    rays[id.x] = ray;
}
