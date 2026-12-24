// The surface at each hit, one pass for each family of looks. A pixel without a hit keeps what it had; nobody reads it.
#include "look.slang"
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
StructuredBuffer<Named> named;
RWStructuredBuffer<Shown> shown;
#if FAMILY == 0
StructuredBuffer<Plain> plains;
#elif FAMILY == 1
StructuredBuffer<Stone> stones;
#elif FAMILY == 2
StructuredBuffer<Water> waters;
#elif FAMILY == 3
StructuredBuffer<Pane> panes;
StructuredBuffer<Cast> casts;
#elif FAMILY == 4
StructuredBuffer<Metal> metals;
#else
#include "film_surface.slang"
#endif
#if FAMILY != 0 && FAMILY != 2 && FAMILY != 5
StructuredBuffer<PieceRest> rest;

// The hit in the unturned space of the pattern.
struct Inside
{
    float3 normal;
    float3 point;         // pattern point and offset
    float3 from_middle;
    float edge;
};
Inside own_of(Hit h)
{
    Inside o;
    o.from_middle = h.pattern_point;
    o.edge = 1e9;
    if (h.row != NO_PIECE)
    {
        PieceRest r = rest[h.row];
        o.from_middle = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
        o.edge = block_edge(o.from_middle, r.full_size);
    }
    o.normal = rotateBack(h.turn, h.normal);
    o.point = h.pattern_point + h.pattern_offset;
    return o;
}
#endif

Shown shown_of(Skin k, float3 tint, float metal)
{
    Shown s;
    s.surface.colour = metal > 0.0 ? k.mirror : saturate(k.colour * tint);
    s.surface.roughness = k.roughness;
    s.surface.normal = k.normal;
    s.surface.metal = metal;
    s.surface.glow = k.glow;
    s.surface.mirror = k.mirror.x;
    s.surface.chalk = k.chalk;
    s.is_lamp = 0;
    return s;
}

// The one place where paint that belongs to a piece can later lie over its material: colour, roughness and glow from
// `h.object`, `h.piece` and `h.pattern_point`, with the size of a pixel there. Paint may contain light: that goes into
// `glow`. Nothing is painted yet.
void paint_over(inout Shown s, Hit h, float pixel) {}

bool find(uint object, out Named n)
{
    uint low = 0, high = frame.objects;
    while (low < high)
    {
        uint middle = (low + high) / 2;
        if (named[middle].object < object) low = middle + 1; else high = middle;
    }
    n = named[min(low, frame.objects - 1)];
    return n.object == object;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    uint at = index_of(id.xy);
    // most pixels end here: ask only for what decides that
    if (rays[at].farthest <= 0.0 || hits[at].distance < 0.0) return;
    Named n;
    if (!find(hits[at].object, n) || n.family != FAMILY_NUMBER) return;
    Hit h = hits[at];
    Ray ray = rays[at];
    float path = ray.travelled + h.distance;
    float3 view = -ray.way;
    float flat_pixel = frame.pixel * path;
    // what is seen by way of a mirror needs no finer detail than it can show
    float pixel = pixel_size(path, frame.pixel, dot(h.normal, view));
    Shown s;
#if FAMILY == 0
    Plain p = plains[n.slot];
    s.surface = { p.colour * h.colour, p.roughness, h.normal, p.metal, p.glow, p.mirror, p.chalk };
    s.is_lamp = 0;
#elif FAMILY == 1
    Inside o = own_of(h);
    Skin k = stone(o.point, o.normal, rotateBack(h.turn, float3(0, 0, 1)), o.edge, pixel, h.seed, stones[n.slot]);
    k.normal = rotate(h.turn, k.normal);
    s = shown_of(k, h.colour, 0.0);
#elif FAMILY == 2
    s = shown_of(water(h.place.xy, frame.time, pixel, h.seed, waters[n.slot]), float3(1.0), 0.0);
#elif FAMILY == 3
    Inside o = own_of(h);
    Skin k = pane(o.point, o.from_middle, o.normal, pixel, h.seed, panes[n.slot]);
    k.normal = rotate(h.turn, k.normal);
    k.glow *= h.colour;
    s = shown_of(k, h.colour, 0.0);
    s.is_lamp = casts[n.slot].cast > 0.0 && h.row != NO_PIECE ? 1 : 0;
#elif FAMILY == 4
    Inside o = own_of(h);
    Skin k = metal(o.point, o.normal, pixel, h.seed, metals[n.slot]);
    k.normal = rotate(h.turn, k.normal);
    s = shown_of(k, h.colour, 1.0);
#else
    s.surface = film_surface(h, flat_pixel, frame.moment);
    s.is_lamp = 0;
#endif
    paint_over(s, h, pixel);
    s.surface.normal = face_eye(s.surface.normal, view);
    shown[at] = s;
}
