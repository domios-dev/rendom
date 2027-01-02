// What a file of triangles says of its own surface: colours, roughness, glow, and pictures by uv. `skins` tells for each
// pixel which triangle its ray has met; the geometry writes it beside the hits.
#ifndef RENDOM_MESH_SKIN_TYPES
#define RENDOM_MESH_SKIN_TYPES
// `src/simple/skins.rs` of rendom-render writes these.
struct MeshSkin
{
    uint first_triangle;    // of this mesh among those of all
    uint first_uv;          // of its corners; NO_UV: it has none
    uint first_part;
    uint parts;
};
struct MeshPart { uint first; uint material; };     // its first triangle, counted in its mesh
struct MeshPaint
{
    uint first;             // its first dot
    uint levels;            // how many versions, each half as large; 0: there is no picture
    uint2 size;
    uint beyond;            // past its sides, two bits for u and two for v: 0 again, 1 mirrored, 2 its last row
    uint light;             // 1: its numbers are those of a screen, 0: plain ones
};
struct MeshMaterial
{
    float3 colour;
    float roughness;
    float3 glow;
    float metal;
    MeshPaint colours;      // multiplies the colour
    MeshPaint roughs;       // green: roughness, blue: metal
    MeshPaint glows;
    MeshPaint normals;
    float normal_scale;
};
#endif

#if !RENDOM_TYPES_ONLY
#ifndef RENDOM_MESH_SKIN
#define RENDOM_MESH_SKIN
#include "rest.slang"
#include "mesh.slang"
#ifndef RENDOM_FAST_ARGS
StructuredBuffer<uint2> skins;          // the triangle, and the shares of its second and third corner in 16 bits each
StructuredBuffer<uint3> mesh_triangles;
StructuredBuffer<float3> mesh_corners;
StructuredBuffer<MeshSkin> mesh_skins;  // one for each mesh, as `meshes`
StructuredBuffer<MeshPart> mesh_parts;
StructuredBuffer<MeshMaterial> mesh_materials;
StructuredBuffer<float2> mesh_uv;
StructuredBuffer<uint> mesh_texels;
#endif
static const uint NO_UV = 0xffffffffu;

// The part a triangle belongs to: the last one that begins at it or before it.
uint meshPartOf(uint row, uint triangle)
{
    MeshSkin s = mesh_skins[mesh_of[storedRow(row)] - 1];
    triangle += meshOf(row).first_triangle - s.first_triangle;
    uint low = 0, high = s.parts;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        if (mesh_parts[s.first_part + middle].first <= triangle) low = middle; else high = middle;
    }
    return low;
}

// A place in the pictures of a mesh, and how far it moves along the two sides of the patch that a pixel covers.
struct MeshUv { float2 at; float2 along; float2 across; };

// view: from the place to the eye, along the axes of the piece. pixel: its size there on a face seen straight.
MeshUv meshUvAt(uint row, uint2 skin, float3 view, float pixel)
{
    MeshUv o = { float2(0.0), float2(0.0), float2(0.0) };
    MeshSkin s = mesh_skins[mesh_of[storedRow(row)] - 1];
    if (s.first_uv == NO_UV) return o;
    MeshRest m = meshOf(row);
    uint3 t = mesh_triangles[m.first_triangle + skin.x];
    float2 shares = float2(uint2(skin.y, skin.y >> 16) & 0xffff) / 65535.0;
    float2 a = mesh_uv[s.first_uv + t.x], to_b = mesh_uv[s.first_uv + t.y] - a, to_c = mesh_uv[s.first_uv + t.z] - a;
    o.at = a + shares.x * to_b + shares.y * to_c;
    float3 half_size = 0.5 * restOf(row).full_size, p = mesh_corners[m.first_corner + t.x] * half_size;
    float3 b = mesh_corners[m.first_corner + t.y] * half_size - p, c = mesh_corners[m.first_corner + t.z] * half_size - p;
    float3 n = cross(b, c);
    float size2 = dot(n, n);
    if (size2 <= 0.0) return o;
    float3 up = n / sqrt(size2), aside = view - up * dot(up, view);
    // as wide as a pixel, and longer the more the face is seen from the side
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

int mesh_beyond(int at, int size, uint how)
{
    if (how == 2) return clamp(at, 0, size - 1);
    int turn = how == 1 ? 2 * size : size, own = at % turn;
    if (own < 0) own += turn;
    return own < size ? own : 2 * size - 1 - own;
}

float3 mesh_dot(MeshPaint p, uint first, int2 size, int2 at)
{
    int2 q = { mesh_beyond(at.x, size.x, p.beyond & 3), mesh_beyond(at.y, size.y, p.beyond >> 2) };
    uint c = mesh_texels[first + uint(q.y * size.x + q.x)];
    float3 s = float3(uint3(c, c >> 8, c >> 16) & 255) / 255.0;
    return p.light == 0 ? s : select(s <= 0.04045, s / 12.92, pow((s + 0.055) / 1.055, 2.4));
}

// Between the four nearest dots of one version.
float3 mesh_level(MeshPaint p, uint level, float2 at)
{
    uint first = p.first;
    for (uint i = 0; i < level; i++) { uint2 s = max(p.size >> i, 1u); first += s.x * s.y; }
    int2 size = int2(max(p.size >> level, 1u));
    float2 q = at * float2(size) - 0.5, low = floor(q), f = q - low;
    int2 o = int2(low);
    float3 top = lerp(mesh_dot(p, first, size, o), mesh_dot(p, first, size, o + int2(1, 0)), f.x);
    float3 foot = lerp(mesh_dot(p, first, size, o + int2(0, 1)), mesh_dot(p, first, size, o + int2(1, 1)), f.x);
    return lerp(top, foot, f.y);
}

static const float MOST_MESH_DOTS = 8.0;

// The mean of a picture over what a pixel covers, as `picture_read` does it for screens; 1 without a picture.
float3 mesh_paint(MeshPaint p, MeshUv uv)
{
    if (p.levels == 0) return float3(1.0);
    float2 size = float2(p.size);
    float a = length(uv.along * size), b = length(uv.across * size);
    float2 way = a > b ? uv.along : uv.across;
    float wide = max(a, b), thin = max(max(min(a, b), wide / MOST_MESH_DOTS), 1e-6);
    float level = clamp(log2(thin) - 0.5, 0.0, float(p.levels - 1));
    uint low = uint(level), high = min(low + 1, p.levels - 1);
    int count = int(clamp(ceil(wide / max(thin, 1.0)), 1.0, MOST_MESH_DOTS));
    float3 sum = float3(0.0);
    for (int i = 0; i < count; i++)
    {
        float2 q = uv.at + way * ((float(i) + 0.5) / float(count) - 0.5);
        float3 c = mesh_level(p, low, q);
        if (high > low && level > float(low)) c = lerp(c, mesh_level(p, high, q), level - float(low));
        sum += c;
    }
    return sum / float(count);
}

// Derive the tangent from the fitted triangle and its UVs. Transform the
// tangent into the same world frame as Hit.normal, including placed copies.
float3 meshMappedNormal(Hit hit, uint3 t, MeshUv uv, MeshMaterial material)
{
    if (material.normals.levels == 0) return hit.normal;
    MeshSkin skin = mesh_skins[mesh_of[storedRow(hit.row)] - 1];
    if (skin.first_uv == NO_UV) return hit.normal;
    MeshRest mesh = meshOf(hit.row);
    PieceRest rest = restOf(hit.row);
    float2 a = mesh_uv[skin.first_uv + t.x];
    float2 ub = mesh_uv[skin.first_uv + t.y] - a;
    float2 uc = mesh_uv[skin.first_uv + t.z] - a;
    float det = ub.x * uc.y - ub.y * uc.x;
    if (abs(det) < 1e-14) return hit.normal;
    float3 p = mesh_corners[mesh.first_corner + t.x];
    float3 b = (mesh_corners[mesh.first_corner + t.y] - p) * rest.full_size;
    float3 c = (mesh_corners[mesh.first_corner + t.z] - p) * rest.full_size;
    float3 local_t = (b * uc.y - c * ub.y) * sign(det);
    float3 local_b = (c * ub.x - b * uc.x) * sign(det);
    float3 tangent = rotate(hit.turn, rotateBack(rest.anchor_turn, local_t));
    float3 bitangent = rotate(hit.turn, rotateBack(rest.anchor_turn, local_b));
    float3 normal = hit.normal;
    tangent -= normal * dot(normal, tangent);
    if (dot(tangent, tangent) < 1e-24) return normal;
    tangent = normalize(tangent);
    float3 perpendicular = cross(normal, tangent);
    perpendicular *= dot(perpendicular, bitangent) < 0.0 ? -1.0 : 1.0;
    float3 map = 2.0 * mesh_paint(material.normals, uv) - 1.0;
    map.xy *= material.normal_scale;
    float3 bumped = tangent * map.x + perpendicular * map.y + normal * map.z;
    return dot(bumped, bumped) > 1e-10 ? normalize(bumped) : normal;
}

#if HAS_OVERPAINT
#ifndef RENDOM_FAST_ARGS
StructuredBuffer<MeshPaint> mesh_overpaints;
#endif

float4 mesh_dot_rgba_pm(MeshPaint p, uint first, int2 size, int2 at)
{
    int2 q = { mesh_beyond(at.x, size.x, p.beyond & 3), mesh_beyond(at.y, size.y, p.beyond >> 2) };
    uint c = mesh_texels[first + uint(q.y * size.x + q.x)];
    float4 s = float4(uint4(c, c >> 8, c >> 16, c >> 24) & 255) / 255.0;
    return float4(s.rgb * s.a, s.a);
}

float4 mesh_level_rgba_pm(MeshPaint p, uint level, float2 at)
{
    uint first = p.first;
    for (uint i = 0; i < level; i++) { uint2 s = max(p.size >> i, 1u); first += s.x * s.y; }
    int2 size = int2(max(p.size >> level, 1u));
    float2 q = at * float2(size) - 0.5, low = floor(q), f = q - low;
    int2 o = int2(low);
    float4 top = lerp(mesh_dot_rgba_pm(p, first, size, o), mesh_dot_rgba_pm(p, first, size, o + int2(1, 0)), f.x);
    float4 foot = lerp(mesh_dot_rgba_pm(p, first, size, o + int2(0, 1)), mesh_dot_rgba_pm(p, first, size, o + int2(1, 1)), f.x);
    return lerp(top, foot, f.y);
}

// Straight sRGB RGB + cover alpha sampled with premultiplied-alpha bilinear/trilinear filtering (zero dark edge fringes).
float4 mesh_paint_rgba(MeshPaint p, MeshUv uv)
{
    if (p.levels == 0) return float4(0.0);
    float2 size = float2(p.size);
    float a = length(uv.along * size), b = length(uv.across * size);
    float2 way = a > b ? uv.along : uv.across;
    float wide = max(a, b), thin = max(max(min(a, b), wide / MOST_MESH_DOTS), 1e-6);
    float level = clamp(log2(thin) - 0.5, 0.0, float(p.levels - 1));
    uint low = uint(level), high = min(low + 1, p.levels - 1);
    int count = int(clamp(ceil(wide / max(thin, 1.0)), 1.0, MOST_MESH_DOTS));
    float4 sum = float4(0.0);
    for (int i = 0; i < count; i++)
    {
        float2 q = uv.at + way * ((float(i) + 0.5) / float(count) - 0.5);
        float4 c = mesh_level_rgba_pm(p, low, q);
        if (high > low && level > float(low)) c = lerp(c, mesh_level_rgba_pm(p, high, q), level - float(low));
        sum += c;
    }
    sum /= float(count);
    float alpha = saturate(sum.a);
    float3 rgb = alpha > 1e-4 ? saturate(sum.rgb / alpha) : float3(0.0);
    return float4(rgb, alpha);
}

float3 overpaint_srgb_to_linear(float3 s)
{
    return select(s <= 0.04045, s / 12.92, pow((s + 0.055) / 1.055, 2.4));
}
#endif
#endif
#endif
