// Tile-masked and compact-edge surface evaluation for the fast rasterizer path.
// Evaluates exact material.film and engine looks (Plain, Stone, Water, Pane, Metal, Screen, Mesh)
// while skipping 90%+ of empty 8x8 tiles via the per-tile family bitmask from resolve_hits.
#include "named.slang"
#include "fast_gbuf.slang"
#if MESHES
#include "mesh_skin.slang"
StructuredBuffer<Named> part_named;
#elif PATTERNS && FAMILY != 0 && FAMILY != 7
#include "rest.slang"
#include "mesh.slang"
StructuredBuffer<uint2> skins;
StructuredBuffer<uint3> mesh_triangles;
#endif
#if MESHES || (PATTERNS && FAMILY != 0 && FAMILY != 7)
#if PATTERNS
StructuredBuffer<uint> mesh_pattern_first;
StructuredBuffer<float3> mesh_patterns;
static const uint NO_PATTERNS = 0xffffffffu;
#endif
#if LOD_MESHLETS
StructuredBuffer<uint3> lod_triangles;
#if LOD_PARTS
StructuredBuffer<uint> lod_meshlet_first_tri;
#if MESHES
StructuredBuffer<uint> lod_meshlet_parts;
#endif
#endif
static const uint LOD_SKIN_BIT = 0x80000000u;

uint3 lodTriangleOf(uint raw)
{
#if LOD_PARTS
    uint m_id = raw >> 6u;
    uint local_tri = raw & 63u;
    return lod_triangles[lod_meshlet_first_tri[m_id] + local_tri];
#else
    return lod_triangles[raw];
#endif
}

#if MESHES
uint lodPartOf(uint raw)
{
#if LOD_PARTS
    return lod_meshlet_parts[raw >> 6u];
#else
    return 0u;
#endif
}
#endif
#endif
#endif
StructuredBuffer<FastHit> hits;
RWStructuredBuffer<FastShown> shown;
#if FAMILY == 7 && HAS_OVERPAINT && STYLE_OVERPAINT && !EDGE_PASS
RWStructuredBuffer<uint> overpaint_px;
#endif

struct SurfaceParams
{
    uint tile_offset;
    uint max_edges;
    uint plane_count;
    uint _pad;
};
ConstantBuffer<SurfaceParams> surf_params;

#if EDGE_PASS
StructuredBuffer<uint> edge_counter;
StructuredBuffer<uint> edge_pixels;
#else
StructuredBuffer<uint> tile_lists;
StructuredBuffer<uint> msaa_meta;
#endif

#if FAMILY != 0 && FAMILY != 7
#include "rest.slang"
struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;
};
StructuredBuffer<PieceNow> now;
StructuredBuffer<PlaneRest> planes;

float4 fastTurnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

float3 fastPatternPoint(PieceRest r, PieceNow n, float3 place)
{
    float3 p = rotateBack(n.turn, place - pieceMiddle(r, n));
    float3 grown = n.size / max(r.full_size, float3(1e-8));
    return rotateBack(r.anchor_turn, p / max(grown, float3(1e-8)) - r.anchor_place);
}

#if PATTERNS
bool fastMeshPatternFromTri(uint row, uint3 tri, float2 shares, out float3 pattern)
{
    uint first = mesh_pattern_first[mesh_of[storedRow(row)] - 1];
    if (first == NO_PATTERNS) { pattern = float3(0.0); return false; }
    uint3 corners = tri + first;
    float3 share = float3(1.0 - shares.x - shares.y, shares);
    float3 a = mesh_patterns[corners.x];
    precise float3 value = a + share.y * (mesh_patterns[corners.y] - a)
                            + share.z * (mesh_patterns[corners.z] - a);
    pattern = value;
    return true;
}
#endif

Hit unpackFullHit(FastHit fh, uint at)
{
    Hit h = fastUnpackHitBasic(fh);
    if (h.row != NO_PIECE)
    {
        PieceRest r = restOf(h.row);
        PieceNow n = now[pieceRow(h.row)];
        h.piece = r.id;
        h.seed = r.seed;
        h.pattern_offset = r.pattern_offset;
#if COPY_BITS
        if (isInCopy(h.row))
        {
            CopyRest k = copy_rest[pieceRow(h.row)];
            PieceRest body = rest[storedRow(h.row)];
            float4 m_turn = turnOf(n.turn, body.rest_turn);
            h.turn = fastTurnAfter(m_turn, r.anchor_turn);
            float3 m_grown = n.size / max(rest[pieceRow(h.row)].full_size, float3(1e-8));
            float3 local_p = rotateBack(body.rest_turn, rotateBack(n.turn, leanBy(-k.lean, h.place - n.place)) / max(m_grown, float3(1e-8)) - body.rest_place * k.scale);
            h.pattern_point = rotateBack(r.anchor_turn, local_p - r.anchor_place);
        }
        else
#endif
        {
            h.turn = fastTurnAfter(n.turn, r.anchor_turn);
            h.pattern_point = fastPatternPoint(r, n, h.place);
        }
#if PATTERNS
        if (isMesh(h.row))
        {
            uint2 sk = skins[at];
            float2 shares = float2(uint2(sk.y, sk.y >> 16u) & 0xffffu) / 65535.0;
#if LOD_MESHLETS
            uint3 tri = (sk.x & LOD_SKIN_BIT) != 0u ? lodTriangleOf(sk.x & ~LOD_SKIN_BIT) : mesh_triangles[meshOf(h.row).first_triangle + sk.x];
#else
            uint3 tri = mesh_triangles[meshOf(h.row).first_triangle + sk.x];
#endif
            float3 baked_pat;
            if (fastMeshPatternFromTri(h.row, tri, shares, baked_pat))
                h.pattern_point = baked_pat;
        }
#endif
    }
    else
    {
        for (uint pi = 0u; pi < surf_params.plane_count; ++pi)
        {
            PlaneRest p = planes[pi];
            if (p.object == h.object)
            {
                h.turn = p.turn;
                h.seed = p.object;
                h.pattern_point = rotateBack(p.turn, h.place - p.middle);
                break;
            }
        }
    }
    return h;
}
#endif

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

struct Inside
{
    float3 normal;
    float3 point;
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

void snow_over(inout Shown s, Hit h, float amount, float pixel)
{
    if (amount <= 0.0) return;
    Relief drift = bumps(h.place, 0.9, 0.55, 0.0, 5, pixel, 951);
    float line = lerp(1.25, 0.16, amount), up = h.normal.z + 0.30 * drift.height;
    float lies = smoothstep(line - 0.07, line + 0.07, up) * smoothstep(0.03, 0.16, h.normal.z);
    if (lies <= 0.0) return;
    Relief fine = bumps(h.place, 0.05, 0.6, 0.0, 4, pixel, 961);
    float3 n = h.normal;
    float3 slope = drift.slope * 0.04 + fine.slope * 0.0018;
    n = normalize(n + float3(0, 0, 0.35) - (slope - n * dot(n, slope)));
    s.surface.colour = lerp(s.surface.colour, float3(0.70, 0.78, 0.88) * (1.0 + 0.06 * fine.height), lies);
    s.surface.normal = normalize(lerp(s.surface.normal, n, lies));
    s.surface.roughness = lerp(s.surface.roughness, 0.92, lies);
    s.surface.metal *= 1.0 - lies;
    s.surface.mirror = lerp(s.surface.mirror, 0.02, lies);
    s.surface.chalk = lerp(s.surface.chalk, 0.8, lies);
    s.surface.glow *= 1.0 - lies;
}

#if MESHES && LOD_MESHLETS && FAMILY == 7
MeshUv meshUvLod(uint row, uint2 skin, float3 view, float pixel)
{
    MeshUv o = { float2(0.0), float2(0.0), float2(0.0) };
    MeshSkin s = mesh_skins[mesh_of[storedRow(row)] - 1];
    if (s.first_uv == NO_UV) return o;
    MeshRest m = meshOf(row);
    uint3 t = lodTriangleOf(skin.x & ~LOD_SKIN_BIT);
    float2 shares = float2(uint2(skin.y, skin.y >> 16) & 0xffff) / 65535.0;
    float2 a = mesh_uv[s.first_uv + t.x], to_b = mesh_uv[s.first_uv + t.y] - a, to_c = mesh_uv[s.first_uv + t.z] - a;
    o.at = a + shares.x * to_b + shares.y * to_c;
    float3 half_size = 0.5 * restOf(row).full_size, p = mesh_corners[m.first_corner + t.x] * half_size;
    float3 b = mesh_corners[m.first_corner + t.y] * half_size - p, c = mesh_corners[m.first_corner + t.z] * half_size - p;
    float3 n = cross(b, c);
    float size2 = dot(n, n);
    if (size2 <= 0.0) return o;
    float3 up = n / sqrt(size2), aside = view - up * dot(up, view);
    float facing = max(abs(dot(up, view)), 0.01), far = length(aside);
    aside = far > 1e-4 ? aside / far : normalize(b);
    float3 ways[2] = { aside * pixel / facing, cross(up, aside) * pixel };
    float2 steps[2];
    for (uint i = 0; i < 2; i++)
        steps[i] = dot(cross(ways[i], c), n) / size2 * to_b + dot(cross(b, ways[i]), n) / size2 * to_c;
    o.along = steps[0];
    o.across = steps[1];
    return o;
}

Surface meshSurfaceLod(Hit hit, uint2 skin_val, float3 view, float pixel)
{
    if (hit.row == NO_PIECE || !isMesh(hit.row)) return plainSurface(hit.colour, 0.6, hit.normal);
    float3 eye = rotate(restOf(hit.row).anchor_turn, rotateBack(hit.turn, view));
    MeshUv uv = meshUvLod(hit.row, skin_val, eye, pixel);
    MeshSkin skin = mesh_skins[mesh_of[storedRow(hit.row)] - 1];
    uint part = lodPartOf(skin_val.x & ~LOD_SKIN_BIT);
    MeshMaterial own = mesh_materials[mesh_parts[skin.first_part + part].material];
    float3 rough = mesh_paint(own.roughs, uv);
    Surface s = plainSurface(own.colour * mesh_paint(own.colours, uv) * hit.colour, clamp(own.roughness * rough.g, 0.03, 1.0), hit.normal);
    if (own.normals.levels != 0)
        s.normal = meshMappedNormal(hit, lodTriangleOf(skin_val.x & ~LOD_SKIN_BIT), uv, own);
    s.metal = saturate(own.metal * rough.b);
    s.glow = own.glow * mesh_paint(own.glows, uv);
    return s;
}

#if HAS_OVERPAINT
float4 meshOverpaintLod(Hit hit, uint2 skin_val, float3 view, float pixel)
{
    if (hit.row == NO_PIECE || !isMesh(hit.row)) return float4(0.0);
    float3 eye = rotate(restOf(hit.row).anchor_turn, rotateBack(hit.turn, view));
    MeshUv uv = meshUvLod(hit.row, skin_val, eye, pixel);
    MeshSkin skin = mesh_skins[mesh_of[storedRow(hit.row)] - 1];
    uint part = lodPartOf(skin_val.x & ~LOD_SKIN_BIT);
    uint mat_idx = mesh_parts[skin.first_part + part].material;
    return mesh_paint_rgba(mesh_overpaints[mat_idx], uv);
}
#endif
#endif

#if EDGE_PASS
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#if FAMILY == 5
    uint want_family = film_pass.family;
#else
    uint want_family = FAMILY_NUMBER;
#endif
    uint at = id.x;
    if (at >= min(edge_counter[0], surf_params.max_edges)) return;
#else
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
#if FAMILY == 5
    uint want_family = film_pass.family;
#else
    uint want_family = FAMILY_NUMBER;
#endif
    uint tile_coord = tile_lists[surf_params.tile_offset + gid.x];
    uint2 pixel_xy = uint2(tile_coord & 0xffffu, tile_coord >> 16u) * 8u + gtid.xy;
    if (any(pixel_xy >= frame.size)) return;
    uint at = pixel_xy.y * frame.size.x + pixel_xy.x;
#endif

    FastHit fh = hits[at];
    if (fh.distance < 0.0) return;
    Named n;
#if MESHES
    if (!find(fh.object, n)) return;
    if (n.parts != 0)
    {
        uint sx = skins[at].x;
#if LOD_MESHLETS
        uint part = (sx & LOD_SKIN_BIT) != 0u ? lodPartOf(sx & ~LOD_SKIN_BIT) : meshPartOf(fh.row, sx);
#else
        uint part = meshPartOf(fh.row, sx);
#endif
        n = part_named[n.parts - 1 + part];
    }
    if (n.family != want_family) return;
#else
    if (!find(fh.object, n) || n.family != want_family) return;
#endif

#if FAMILY != 0 && FAMILY != 7
    Hit h = unpackFullHit(fh, at);
#else
    Hit h = fastUnpackHitBasic(fh);
#endif
#if EDGE_PASS
    uint2 edge_px;
    Ray ray = fastEdgeRay(edge_pixels[at], edge_px);
#else
    Ray ray = fastPrimaryRay(pixel_xy, msaa_meta[at]);
#endif
    float path = abs(ray.travelled) + h.distance;
    float3 view = -ray.way;
    float flat_pixel = frame.pixel * path;
    float pixel = pixel_size(path, frame.pixel, dot(h.normal, view));
    Shown s;
#if FAMILY == 2 || FAMILY == 5
    running = true;
#endif
#if FAMILY == 0
    Plain p = plains[n.slot];
    s.surface = { p.colour * h.colour, p.roughness, h.normal, p.metal, p.glow, p.mirror, p.chalk };
    s.is_lamp = p.rim_receiver >= 0.5 ? RIM_MARKED : 0u;
#elif FAMILY == 1
    Inside o = own_of(h);
    if (h.row != NO_PIECE && shape_at(h.row).y != 0) o.edge = max(o.edge - stones[n.slot].bevel, 0.0);
    Skin k = stone(o.point, o.normal, rotateBack(h.turn, float3(0, 0, 1)), o.edge, pixel, h.seed, stones[n.slot]);
    k.normal = rotate(h.turn, k.normal);
    s = shown_of(k, h.colour, 0.0);
#elif FAMILY == 2
    s = shown_of(water(h.place.xy, time_here(), pixel, h.seed, waters[n.slot]), float3(1.0), 0.0);
    s.is_lamp = FAST_WATER | (waters[n.slot].ripple_height > 0.0 ? RUNS : 0) | (uint(255.0 * waters[n.slot].dark + 0.5) << DIM_AT);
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
#if HAS_OVERPAINT
    float4 ov = float4(0.0);
#endif
#if LOD_MESHLETS
    if ((skins[at].x & LOD_SKIN_BIT) != 0u)
    {
        s.surface = meshSurfaceLod(h, skins[at], view, flat_pixel);
#if HAS_OVERPAINT
        ov = meshOverpaintLod(h, skins[at], view, flat_pixel);
#endif
    }
    else
#endif
    {
        mesh_is_here(skins[at], view, flat_pixel);
        s.surface = meshSurface(h);
#if HAS_OVERPAINT
        ov = meshOverpaint(h);
#endif
    }
    s.surface.colour = saturate(s.surface.colour * look.tint);
    s.surface.roughness = clamp(s.surface.roughness * look.roughness, 0.03, 1.0);
    s.surface.glow *= look.glow;
    s.surface.mirror = look.mirror;
    s.surface.chalk = look.chalk;
#if HAS_OVERPAINT
#if STYLE_OVERPAINT
#if !EDGE_PASS
    if (ov.a > 0.0)
    {
        uint4 q = uint4(round(saturate(ov) * 255.0));
        overpaint_px[at] = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);
    }
#endif
#else
    if (ov.a > 0.0)
    {
        s.surface.colour = lerp(s.surface.colour, overpaint_srgb_to_linear(ov.rgb), ov.a);
    }
#endif
#endif
    s.is_lamp = 0;
#elif FAMILY == 6
    float finer = clamp(1920.0 / float(max(frame.size.y, 1u)), 1.0, 4.0);
    float3 place = h.place, normal = h.normal, eye = view;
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
    s.surface.normal = face_eye(s.surface.normal, view);
    if (frame.unlit != 0u && (n.unlit != 0u || s.surface.roughness < A_MIRROR)) s.is_lamp |= RUNS;
    shown[at] = fastPackShown(s);
}
