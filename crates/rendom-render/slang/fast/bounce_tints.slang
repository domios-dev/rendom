#include "look.slang"
#include "fast_gbuf.slang"

uint bounceObject(StructuredBuffer<Named> names, uint object)
{
    uint low = 0u, high = frame.objects;
    while (low < high)
    {
        uint middle = (low + high) / 2u;
        uint other = names[middle].object;
        if (other == object) return middle;
        if (object < other) high = middle;
        else low = middle + 1u;
    }
    return frame.objects;
}

static const float BOUNCE_TINT_SCALE = 1024.0;

#if BUILD_BOUNCE_TINTS
StructuredBuffer<FastHit> hits;
StructuredBuffer<FastShown> shown;
StructuredBuffer<Named> names;
RWStructuredBuffer<uint4> bounce_tints;

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // Sample one location in each 4-pixel square so small distinct objects still receive
    // accurate primary-camera bounce tints without dark under-sampling artifacts.
    uint2 pixel = id.xy * 4u + uint2((id.y * 3u + 1u) % 4u, (id.x * 3u + 2u) % 4u);
    if (any(pixel >= frame.size)) return;
    uint at = index_of(pixel);
    FastHit hit = hits[at];
    if (hit.distance < 0.0) return;
    uint object = bounceObject(names, hit.object);
    if (object == frame.objects) return;
    Skin skin = skin_of(fastUnpackShown(shown[at]));
    uint3 colour = uint3(clamp(skin.colour, 0.0, 8.0) * BOUNCE_TINT_SCALE + 0.5);
    uint3 glow = uint3(clamp(skin.glow, 0.0, 8.0) * BOUNCE_TINT_SCALE + 0.5);
    uint row = 2u * object;
    InterlockedAdd(bounce_tints[row].x, colour.x);
    InterlockedAdd(bounce_tints[row].y, colour.y);
    InterlockedAdd(bounce_tints[row].z, colour.z);
    InterlockedAdd(bounce_tints[row].w, 1u);
    InterlockedAdd(bounce_tints[row + 1u].x, glow.x);
    InterlockedAdd(bounce_tints[row + 1u].y, glow.y);
    InterlockedAdd(bounce_tints[row + 1u].z, glow.z);
}
#endif
