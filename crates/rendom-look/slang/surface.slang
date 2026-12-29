// The surface at each hit, one pass for each family of looks. A pixel without a hit keeps what it had; nobody reads it.
#include "named.slang"
#include "slots.slang"
#if MESHES
#include "mesh_skin.slang"
StructuredBuffer<Named> part_named;
#endif
StructuredBuffer<Hit> hits;
StructuredBuffer<Ray> rays;
#if FAMILY == 2 || FAMILY == 5
StructuredBuffer<Path> paths;
#endif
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
#elif FAMILY == 7
StructuredBuffer<Mesh> mesh_looks;
#include "film_mesh.slang"
#elif FAMILY == 6
#include "screen.slang"
#else
struct FilmPass { uint family; };
ConstantBuffer<FilmPass> film_pass;
#include "film_mesh.slang"
#include "film_surface.slang"
#endif
#if FAMILY != 0 && FAMILY != 2 && FAMILY != 5 && FAMILY != 7
#include "edges.slang"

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
        PieceRest r = restOf(h.row);
        o.from_middle = r.anchor_place + rotate(r.anchor_turn, h.pattern_point);
        o.edge = piece_edge(h.row, o.from_middle, r.full_size);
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

// Snow on what looks up. It lies on the piece as the piece lies now, so it is made for things that stand still.
void snow_over(inout Shown s, Hit h, float amount, float pixel)
{
    if (amount <= 0.0) return;
    // thick and thin places, in the world, so that drifts run on from stone to stone
    Relief drift = bumps(h.place, 0.9, 0.55, 0.0, 5, pixel, 951);
    float line = lerp(1.25, 0.16, amount), up = h.normal.z + 0.30 * drift.height;
    // an upright wall stays bare however much falls
    float lies = smoothstep(line - 0.07, line + 0.07, up) * smoothstep(0.03, 0.16, h.normal.z);
    if (lies <= 0.0) return;
    Relief fine = bumps(h.place, 0.05, 0.6, 0.0, 4, pixel, 961);
    float3 n = h.normal;
    float3 slope = drift.slope * 0.04 + fine.slope * 0.0018;
    // it fills the relief and rounds what is under it
    n = normalize(n + float3(0, 0, 0.35) - (slope - n * dot(n, slope)));
    s.surface.colour = lerp(s.surface.colour, float3(0.70, 0.78, 0.88) * (1.0 + 0.06 * fine.height), lies);
    s.surface.normal = normalize(lerp(s.surface.normal, n, lies));
    s.surface.roughness = lerp(s.surface.roughness, 0.92, lies);
    s.surface.metal *= 1.0 - lies;
    s.surface.mirror = lerp(s.surface.mirror, 0.02, lies);
    s.surface.chalk = lerp(s.surface.chalk, 0.8, lies);
    s.surface.glow *= 1.0 - lies;
}

// The one place where paint that belongs to a piece can later lie over its material: colour, roughness and glow from
// `h.object`, `h.piece` and `h.pattern_point`, with the size of a pixel there. Paint may contain light: that goes into
// `glow`. Nothing is painted yet.
void paint_over(inout Shown s, Hit h, float pixel) {}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= frame.size)) return;
    if (slot_empty(id.xy)) return;
    uint at = index_of(id.xy);
    // most pixels end here: ask only for what decides that
    if (rays[at].farthest <= 0.0 || hits[at].distance < 0.0) return;
    Named n;
#if FAMILY == 5
    uint want_family = film_pass.family;
#else
    uint want_family = FAMILY_NUMBER;
#endif
#if MESHES
    if (!find(hits[at].object, n)) return;
    if (n.parts != 0) n = part_named[n.parts - 1 + meshPartOf(hits[at].row, skins[at].x)];
    if (n.family != want_family) return;
#else
    if (!find(hits[at].object, n) || n.family != want_family) return;
#endif
    Hit h = hits[at];
    Ray ray = rays[at];
    float path = abs(ray.travelled) + h.distance;
    float3 view = -ray.way;
    float flat_pixel = frame.pixel * path;
    // what is seen by way of a mirror needs no finer detail than it can show
    float pixel = pixel_size(path, frame.pixel, dot(h.normal, view));
    Shown s;
#if FAMILY == 2 || FAMILY == 5
    running = frame.bounce == 0 || runs(paths[at].soft);
#endif
#if FAMILY == 0
    Plain p = plains[n.slot];
    s.surface = { p.colour * h.colour, p.roughness, h.normal, p.metal, p.glow, p.mirror, p.chalk };
    s.is_lamp = p.rim_receiver >= 0.5 ? RIM_MARKED : 0u;
#elif FAMILY == 1
    Inside o = own_of(h);
    // the bevel of a shape is edge from side to side; a box has none in its faces
    if (h.row != NO_PIECE && shape_at(h.row).y != 0) o.edge = max(o.edge - stones[n.slot].bevel, 0.0);
    Skin k = stone(o.point, o.normal, rotateBack(h.turn, float3(0, 0, 1)), o.edge, pixel, h.seed, stones[n.slot]);
    k.normal = rotate(h.turn, k.normal);
    s = shown_of(k, h.colour, 0.0);
#elif FAMILY == 2
    s = shown_of(water(h.place.xy, time_here(), pixel, h.seed, waters[n.slot]), float3(1.0), 0.0);
    // the ripples are all that moves in water; without them it is a dark mirror that stands still
    s.is_lamp = (waters[n.slot].ripple_height > 0.0 ? RUNS : 0) | (uint(255.0 * waters[n.slot].dark + 0.5) << DIM_AT);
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
#elif FAMILY == 7
    Mesh look = mesh_looks[n.slot];
    mesh_is_here(skins[at], view, flat_pixel);
    s.surface = meshSurface(h);
    s.surface.colour = saturate(s.surface.colour * look.tint);
    s.surface.roughness = clamp(s.surface.roughness * look.roughness, 0.03, 1.0);
    s.surface.glow *= look.glow;
    s.surface.mirror = look.mirror;
    s.surface.chalk = look.chalk;
    s.is_lamp = 0;
#elif FAMILY == 6
    // a small picture shows it as fine as it can, not as the final
    float finer = clamp(1920.0 / float(max(frame.size.y, 1u)), 1.0, 4.0);
    // where the thing rests: there the picture lies on it, and it takes it along
    float3 place = h.place, normal = h.normal, eye = view;
    float4 turn = float4(0, 0, 0, 1);
    if (h.row != NO_PIECE)
    {
        Inside o = own_of(h);
        PieceRest r = restOf(h.row);
#if COPY_BITS
        // the screen of a model lies in the model, whatever its copy does
        if (isInCopy(h.row))
        {
            float scale = copy_rest[pieceRow(h.row)].scale;
            r = rest[storedRow(h.row)];
            o.from_middle /= scale;
            finer /= scale;
        }
#endif
        place = r.rest_place + rotate(r.rest_turn, o.from_middle);
        // `turn` of a hit leads from the pattern to the world, and the pattern may be turned in its piece
        normal = rotate(r.rest_turn, rotate(r.anchor_turn, o.normal));
        eye = rotate(r.rest_turn, rotate(r.anchor_turn, rotateBack(h.turn, view)));
    }
    s.surface = screen(screens[n.slot], place, normal, eye, flat_pixel * finer);
    s.surface.normal = h.normal;
    s.surface.glow *= h.colour;
    s.is_lamp = screens[n.slot].cast > 0.0 ? 1 : 0;
    if (screens[n.slot].clear > 0.0)
    {
        float pic_luma = brightness(s.surface.glow);
        float opacity = saturate(pic_luma / (0.35 + pic_luma));
        float transmit = screens[n.slot].clear * (1.0 - 0.85 * opacity);
        s.is_lamp |= CLEAR_SCREEN | (uint(round(saturate(transmit) * 255.0)) << DIM_AT);
    }
#else
#if MESHES
    mesh_is_here(skins[at], view, flat_pixel);
#endif
    s.surface = film_surface(h, flat_pixel, moment_here());
    s.is_lamp = 0;
#endif
#if FAMILY == 0 || FAMILY == 1 || FAMILY == 4 || FAMILY == 7
    snow_over(s, h, n.snow, pixel);
#endif
    paint_over(s, h, pixel);
    s.surface.normal = face_eye(s.surface.normal, view);
    if (frame.unlit != 0 && (n.unlit != 0 || s.surface.roughness < A_MIRROR)) s.is_lamp |= RUNS;
    shown[at] = s;
}
