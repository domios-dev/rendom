// What a ray meets: pieces in two ray structures, planes, and the distance field of the film.
// Included by trace.slang and shadow.slang, which differ only in what they write.
//
// SHAPES 1: some pieces are other convex bodies than boxes. A film without shapes is compiled without these lines.
#ifndef SHAPES
#define SHAPES 0
#endif
// LETTERS 1: some of the shapes are words, see letters.slang. Only together with SHAPES.
#ifndef LETTERS
#define LETTERS 0
#endif
// FORMS 1: some of them are named shapes, see forms.slang. Only together with SHAPES, too.
#ifndef FORMS
#define FORMS 0
#endif
// MESHES 1: some pieces are meshes of triangles, see mesh.slang. They need no SHAPES.
#ifndef MESHES
#define MESHES 0
#endif
// CUTS 1: pictures cut something out of some of them.
#ifndef CUTS
#define CUTS 0
#endif
// PATTERNS 1: some meshes carry baked `pattern_point` from `_RENDOM_PATTERN` (only on trace.slang).
#ifndef PATTERNS
#define PATTERNS 0
#endif
#include "carve.slang"
#include "rendom/hit_metadata.slang"
#if LETTERS || FORMS
#include "body.slang"
#endif
#if LETTERS
#include "letters.slang"
#endif
#if FORMS
#include "forms.slang"
#endif
import hit;
import piece;
import film;
import random;
#if FIELD
import film_field;
#endif

struct PlaneRest
{
    float3 middle;
    uint object;
    float4 turn;
    float3 size;
    uint seen;           // as in RowRange
};

struct WorldParams
{
    uint2 size;          // rays in a row, rows
    int tick;
    uint frame;
    float3 field_low;    // the box the field lies in
    uint steps;          // most steps of a march
    float3 field_high;
    uint planes;
    uint has_flying;
    uint has_landed;
    uint rays;
    float pixel;         // size of a pixel one metre away
    uint seen;           // the bit of these rays, see src/world.rs
    uint seen_dull;      // the bit of those among them that come from a dull surface
    uint has_unlit;
    uint only_unlit;     // 1: these rays ask for nothing else
    uint each;           // rays of one pixel in a list for shadow
    float widest;        // of all pieces with a shape: no ray stays longer in one of their boxes
    uint has_boxes;      // beside the shapes
    uint goes_on;        // 1: each ray starts at a hit that is known
    uint first_body;     // with copies: the row of the first body of a model
};
RENDOM_PUSH_CONSTANT ConstantBuffer<WorldParams> params;

// The bit of the ray at hand.
static uint seen_by = params.seen;

RaytracingAccelerationStructure flying;
RaytracingAccelerationStructure landed;
RaytracingAccelerationStructure unlit;   // pieces that light does not notice
#include "rest.slang"
#if COPY_BITS
StructuredBuffer<uint> body_objects;     // for each body of a model the number of its stone
#endif
#if MESHES
#include "mesh.slang"
StructuredBuffer<uint3> mesh_triangles;
StructuredBuffer<float3> mesh_corners;   // in the box from -1 to 1
StructuredBuffer<uint> mesh_normals;     // folded onto an octahedron, two times 16 bits
StructuredBuffer<uint> mesh_colours;     // roots of red, green and blue, 10 bits each
static const uint NO_COLOURS = 0xffffffffu;
// Boxes and shapes have the four bits of `seen_by` in the mask of the hardware, meshes the four above them. So whoever
// asks for one kind passes by the other without a word.
static const uint TO_MESH = 4;
#define SEEN_BY (seen_by | seen_by << TO_MESH)
#else
#define SEEN_BY seen_by
#endif
StructuredBuffer<PieceNow> now;
StructuredBuffer<float> depths;      // of the relief of each object, 0: plain boxes
StructuredBuffer<Stone> stones;
StructuredBuffer<PlaneRest> planes;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<uint> counts;     // two words for each number, the low one first

static const uint COUNT_RAYS = 0, COUNT_MARCHED = 1, COUNT_RAN_OUT = 2, COUNT_REFUSED = 3,
                  COUNT_CARVED = 4, COUNT_CARVED_OUT = 5;

void count(uint which, bool yes)
{
    uint more = WaveActiveCountBits(yes);
    if (more == 0 || !WaveIsFirstLane()) return;
    uint before;
    InterlockedAdd(counts[2 * which], more, before);
    if (before + more < before) InterlockedAdd(counts[2 * which + 1], 1);
}

// 0: no ray. 1: a good one. 2: numbers no ray can have; the hardware must never see them.
uint kindOf(Ray ray)
{
    if (ray.farthest == 0.0) return 0;
    float length2 = dot(ray.way, ray.way);
    bool good = ray.farthest > 0.0 && length2 > 0.99 && length2 < 1.01 && all(abs(ray.from) < 1e7);
    return good ? 1 : 2;
}

// ------------------------------------------------------------------------------ pieces

struct Found
{
    float t;             // below 0: nothing
    uint row;
    bool at_rest;
    float3 normal;       // in the piece's own space
#if SHAPES
    bool leaves;         // the ray started in the body and comes out here
#endif
#if MESHES
    uint triangle;       // of a mesh, and the shares of its second and third corner
    float2 shares;
#endif
};
#if MESHES
#define NO_TRIANGLE , 0, float2(0.0)
#else
#define NO_TRIANGLE
#endif
#if SHAPES
#define NOTHING_YET { ray.farthest, NO_PIECE, false, float3(0.0), false NO_TRIANGLE }
// what a picture cuts is not opaque either, so then the loop passes by the shapes
#if CUTS
#define ONLY_BOXES RAY_FLAG_NONE
#else
#define ONLY_BOXES RAY_FLAG_CULL_NON_OPAQUE
#endif
#else
#define NOTHING_YET { ray.farthest, NO_PIECE, false, float3(0.0) NO_TRIANGLE }
#define ONLY_BOXES RAY_FLAG_NONE
#endif

PieceNow pieceAt(uint row, bool at_rest)
{
    if (!at_rest) return now[row];
    PieceRest r = rest[row];
    PieceNow n = { r.rest_place, row, r.rest_turn, r.full_size, 1 };
    return n;
}

// A ray in the space of a box: from its middle, along its edges.
struct OwnRay
{
    Block block;
    float3 from;
    float3 way;
};

#if COPY_BITS
// A body in a copy, in the space of the model but in metres: how the copy stands, and what it has grown to.
struct Copied
{
    PieceNow now;
    CopyRest rest;
    float3 grown;        // 1 at full size
    PieceRest body;
};

Copied copiedAt(uint row, bool at_rest)
{
    Copied c;
    uint copy = pieceRow(row);
    c.now = pieceAt(copy, at_rest);
    c.rest = copy_rest[copy];
    c.grown = c.now.size / rest[copy].full_size;
    c.body = scaledBody(rest[storedRow(row)], c.rest.scale);
    return c;
}

float3 intoCopy(Copied c, float3 way) { return rotateBack(c.now.turn, leanBy(-c.rest.lean, way)) / c.grown; }

// A normal in the space of the body, brought into the world. A lean moves it the other way than a place.
float3 normalOf(Copied c, float3 normal)
{
    float3 n = rotate(c.now.turn, rotate(c.body.rest_turn, normal) / c.grown);
    n.z -= dot(c.rest.lean, n.xy);
    return normalize(n);
}

// `way` keeps the length that makes the distance along the ray the same as in the world.
OwnRay ownRayInCopy(Ray ray, uint row, bool at_rest)
{
    Copied c = copiedAt(row, at_rest);
    OwnRay own;
    own.block.size = c.body.full_size;
    own.block.to_anchor = -c.body.anchor_place;
    own.block.anchor_turn = c.body.anchor_turn;
    own.block.pattern_offset = c.body.pattern_offset + rest[pieceRow(row)].pattern_offset;
    own.block.seed = randomOfElement(rest[pieceRow(row)].seed, c.body.seed);
#if SHAPES
    own.block.shaped = false;
    own.block.cut_box = false;
#endif
    own.from = rotateBack(c.body.rest_turn, intoCopy(c, ray.from - c.now.place) - c.body.rest_place);
    own.way = rotateBack(c.body.rest_turn, intoCopy(c, ray.way));
    return own;
}

// The row of what a ray met: a piece, or the body of a copy whose triangle it is.
uint rowMet(uint instance, uint triangle)
{
    if (copy_rest[instance].first == NO_COPY) return instance;
#if MESHES
    // a mesh is the only body of its model
    if (mesh_of[copy_rest[instance].first] != 0) triangle = 0;
#endif
    return rowInCopy(instance, triangle / 12);
}
uint sideMet(uint triangle) { return triangle % 12 / 2; }
uint objectMet(uint row, uint object) { return isInCopy(row) ? body_objects[storedRow(row) - params.first_body] : object; }
#else
uint rowMet(uint instance, uint triangle) { return instance; }
uint sideMet(uint triangle) { return triangle / 2; }
uint objectMet(uint row, uint object) { return object; }
#endif

OwnRay ownRay(Ray ray, uint row, bool at_rest)
{
#if COPY_BITS
    if (isInCopy(row)) return ownRayInCopy(ray, row, at_rest);
#endif
    PieceRest r = rest[row];
    PieceNow n = pieceAt(row, at_rest);
    float3 middle = r.anchor_place * (1.0 - n.size / r.full_size);
    OwnRay own;
    own.block.size = n.size;
    own.block.to_anchor = middle - r.anchor_place;
    own.block.anchor_turn = r.anchor_turn;
    own.block.pattern_offset = r.pattern_offset;
    own.block.seed = r.seed;
#if SHAPES
    own.block.shaped = false;
    own.block.cut_box = false;
#endif
    own.from = rotateBack(n.turn, ray.from - n.place) - middle;
    own.way = rotateBack(n.turn, ray.way);
    return own;
}

#if MESHES
float3 unfoldNormal(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}

#if CUTS
// The pictures that cut something out, and where they lie on the triangles. `src/meshes.rs` writes both.
struct CutMesh
{
    uint first_triangle;     // of this mesh among those of all
    uint first_uv;           // of its corners
    uint first_part;
    uint parts;
    uint voxel_dot;          // byte offset into cut_dots of prefiltered 3D voxel density grid (0xffffffff if none)
    uint3 voxel_dims;
    float3 voxel_min;        // voxel grid bounds in normalized [-1, 1]^3 mesh_corners space
    uint _pad0;
    float3 voxel_max;
    uint _pad1;
};
struct CutPart
{
    uint first;              // its first triangle, counted in its mesh
    uint first_dot;          // four dots in a word
    uint levels;
    uint2 size;
    uint beyond;             // two bits for u and two for v: 0 again, 1 mirrored, 2 its last row
};
StructuredBuffer<CutMesh> cut_meshes;
StructuredBuffer<CutPart> cut_parts;
StructuredBuffer<float2> cut_uv;
StructuredBuffer<uint> cut_dots;

int beyondDot(int at, int size, uint how)
{
    if (how == 2) return clamp(at, 0, size - 1);
    int turn = how == 1 ? 2 * size : size, own = at % turn;
    if (own < 0) own += turn;
    return own < size ? own : 2 * size - 1 - own;
}

float cutDot(CutPart p, uint first, int2 size, int2 at)
{
    uint dot = first + uint(beyondDot(at.y, size.y, p.beyond >> 2) * size.x + beyondDot(at.x, size.x, p.beyond & 3));
    return float(cut_dots[dot / 4] >> 8 * (dot % 4) & 255) / 255.0;
}

// Is there something of the mesh where the ray meets this triangle? Near by the picture has an edge, as sharp as its dots
// allow. Farther than a pixel for each dot it tells which share of a place is covered, and so many of the rays are held:
// far leaves neither vanish nor flicker, and their shadows agree with them.
bool cutThere(Ray ray, uint row, uint triangle, float2 shares, float t)
{
    MeshRest m = meshOf(row);
    CutMesh c = cut_meshes[mesh_of[storedRow(row)] - 1];
    uint mine = m.first_triangle - c.first_triangle + triangle, low = 0, high = c.parts;
    while (high - low > 1)
    {
        uint middle = (low + high) / 2;
        if (cut_parts[c.first_part + middle].first <= mine) low = middle; else high = middle;
    }
    CutPart p = cut_parts[c.first_part + low];
    uint3 corners = mesh_triangles[m.first_triangle + triangle];
    float2 a = cut_uv[c.first_uv + corners.x], b = cut_uv[c.first_uv + corners.y] - a, d = cut_uv[c.first_uv + corners.z] - a;
    float2 at = a + shares.x * b + shares.y * d, size = float2(p.size);
    float3 half_size = 0.5 * restOf(row).full_size;
    float3 c0 = mesh_corners[m.first_corner + corners.x];
    float3 c1 = mesh_corners[m.first_corner + corners.y];
    float3 c2 = mesh_corners[m.first_corner + corners.z];
    float3 q = c0 * half_size;
    float3 along = c1 * half_size - q, up = c2 * half_size - q;
    // dots on the triangle for each square metre of it
    float dots = abs(b.x * d.y - b.y * d.x) * size.x * size.y / max(length(cross(along, up)), 1e-12);
    float pixel = params.pixel * (ray.travelled + t), level = 0.5 * log2(max(dots * pixel * pixel, 1e-12));
    if (level <= 0.0 || p.levels < 2)
    {
        float2 place = at * size - 0.5, floor_of = floor(place), f = place - floor_of;
        int2 o = int2(floor_of), whole = int2(p.size);
        float top = lerp(cutDot(p, p.first_dot, whole, o), cutDot(p, p.first_dot, whole, o + int2(1, 0)), f.x);
        float foot = lerp(cutDot(p, p.first_dot, whole, o + int2(0, 1)), cutDot(p, p.first_dot, whole, o + int2(1, 1)), f.x);
        return lerp(top, foot, f.y) >= 0.5;
    }
    uint which = min(uint(ceil(level)), p.levels - 1), first = p.first_dot;
    for (uint i = 0; i < which; i++) { uint2 s = max(p.size >> i, 1u); first += s.x * s.y; }
    int2 less = int2(max(p.size >> which, 1u));
    float cov = cutDot(p, first, less, int2(floor(at * float2(less))));
    // When a foliage mesh carries prefiltered 3D voxels, cross-fade into voxel density BEFORE the card falls below ~16 dots across.
    if (c.voxel_dot != 0xffffffffu)
    {
        float card_dots = float(min(p.size.x, p.size.y)) * exp2(-level);
        if (card_dots < 18.0)
        {
            float3 p_norm = c0 * (1.0 - shares.x - shares.y) + c1 * shares.x + c2 * shares.y;
            float3 u = saturate((p_norm - c.voxel_min) / max(c.voxel_max - c.voxel_min, float3(1e-5)));
            uint3 cell = min(uint3(floor(u * float3(c.voxel_dims))), c.voxel_dims - 1u);
            uint vdot = c.voxel_dot + (cell.z * c.voxel_dims.y + cell.y) * c.voxel_dims.x + cell.x;
            float vcov = float((cut_dots[vdot / 4u] >> (8u * (vdot % 4u))) & 255u) / 255.0;
            float blend = smoothstep(18.0, 14.0, card_dots);
            cov = lerp(cov, vcov, blend);
        }
    }
    uint dice = randomOfElement(asuint(ray.way.x) ^ asuint(ray.way.y) * 31u ^ asuint(ray.from.x) * 131u ^ asuint(ray.from.z), row ^ triangle);
    return cov > randomUnit(dice);
}
#define CUT_THERE(q, at_rest) cutThere(ray, rowMet(q.CandidateInstanceID(), q.CandidatePrimitiveIndex()), \
    q.CandidatePrimitiveIndex() + (q.CandidateGeometryIndex() != 0 ? meshOf(rowMet(q.CandidateInstanceID(), 0)).solid : 0), \
    q.CandidateTriangleBarycentrics(), q.CandidateTriangleRayT())
#endif

// What a ray sees of a triangle: the normal between those of its corners, turned towards the ray, for a mesh is seen from
// both sides. `shift` leads from the flat triangle to the round surface it stands for, never into the body: whoever goes
// on from there is not caught by the triangle it stands on, so no facet stays black at the border of light and shade.
// The idea is Johannes Hanika's, "Hacking the Shadow Terminator", Ray Tracing Gems II.
// All in the own space of the piece, in metres.
void meshFace(OwnRay own, uint row, uint triangle, float2 shares, out float3 normal, out float3 shift)
{
    MeshRest m = meshOf(row);
    uint3 corners = mesh_triangles[m.first_triangle + triangle] + m.first_corner;
    float3 half_size = 0.5 * own.block.size, share = float3(1.0 - shares.x - shares.y, shares);
    float3 places[3], normals[3], place = float3(0.0);
    normal = float3(0.0);
    for (uint i = 0; i < 3; i++)
    {
        places[i] = mesh_corners[corners[i]] * half_size;
        // stretched, a slanted face turns; its normal turns the other way
        normals[i] = normalize(unfoldNormal(mesh_normals[corners[i]]) * m.size / own.block.size);
        place += share[i] * places[i];
        normal += share[i] * normals[i];
    }
    float3 face = cross(places[1] - places[0], places[2] - places[0]);
    if (dot(face, own.way) > 0.0) face = -face;
    if (dot(normal, normal) < 1e-8) normal = face;
    float side = dot(normal, face) < 0.0 ? -1.0 : 1.0;
    normal = normalize(side * normal);
    shift = float3(0.0);
#if POOL_MESHES
    if (meshKeepsHitPlace(m)) return;
#endif
    for (uint k = 0; k < 3; k++)
    {
        float3 n = side * normals[k];
        shift -= share[k] * min(dot(place - places[k], n), 0.0) * n;
    }
    // C0-continuous tangent-plane clearance across shared edges (handles saddle
    // and concave creases as well as convex domes without seams on large meshes).
    // Active only where the smooth normal bends noticeably from the flat face;
    // zero on flat triangles and nearly-flat multi-km terrain.
    float face_len2 = dot(face, face);
    float bend = face_len2 > 0.0 ? smoothstep(0.998, 0.985, dot(face * rsqrt(face_len2), normal)) : 0.0;
    float3 lifted = place + shift;
    float rem = 2.5 * bend * (share.x * max(dot(places[0] - lifted, normal), 0.0)
                            + share.y * max(dot(places[1] - lifted, normal), 0.0)
                            + share.z * max(dot(places[2] - lifted, normal), 0.0));
    shift += rem * normal;
}

// The colour that the corners of a mesh give this place. It multiplies that of the look, as the tone of a piece does.
float3 meshColour(uint row, uint triangle, float2 shares)
{
    MeshRest m = meshOf(row);
    if (m.first_colour == NO_COLOURS) return float3(1.0);
    uint3 corners = mesh_triangles[m.first_triangle + triangle] + m.first_colour;
    float3 share = float3(1.0 - shares.x - shares.y, shares), colour = float3(0.0);
    for (uint i = 0; i < 3; i++)
    {
        uint c = mesh_colours[corners[i]];
        float3 root = float3(uint3(c, c >> 10, c >> 20) & 1023) / 1023.0;
        colour += share[i] * root * root;
    }
    return colour;
}

#if PATTERNS
StructuredBuffer<uint> mesh_pattern_first;  // for each mesh: first corner in mesh_patterns, or NO_PATTERNS
StructuredBuffer<float3> mesh_patterns;
static const uint NO_PATTERNS = 0xffffffffu;

// Baked `pattern_point` from `_RENDOM_PATTERN` when this mesh carries it; false leaves the piece's own patternPoint.
bool meshPattern(uint row, uint triangle, float2 shares, out float3 pattern)
{
    uint first = mesh_pattern_first[mesh_of[storedRow(row)] - 1];
    if (first == NO_PATTERNS) { pattern = float3(0.0); return false; }
    MeshRest m = meshOf(row);
    uint3 corners = mesh_triangles[m.first_triangle + triangle] + first;
    float3 a = mesh_patterns[corners.x];
    // Pattern components can encode integer labels. Preserve a constant component exactly.
    precise float3 value = a + shares.x * (mesh_patterns[corners.y] - a)
                            + shares.y * (mesh_patterns[corners.z] - a);
    pattern = value;
    return true;
}
#endif

// A normal between corners may look away from a ray that grazes the triangle. Then it is turned as little as needed.
float3 facingRay(float3 normal, float3 way)
{
    float away = dot(normal, way) + 0.01;
    return away > 0.0 ? normalize(normal - away * way) : normal;
}

// Does a mesh stand in the way?
bool anyMesh(RaytracingAccelerationStructure pieces, Ray ray)
{
    RayDesc desc = { ray.from, 0.0, ray.way, ray.farthest };
#if CUTS
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, seen_by << TO_MESH, desc);
    while (q.Proceed()) if (CUT_THERE(q, false)) q.CommitNonOpaqueTriangleHit();
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, seen_by << TO_MESH, desc);
    q.Proceed();
#endif
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
#endif

struct Carving
{
    bool any;
    bool ran_out;
};

// True when the ray goes through the part of the box that is solid stone under any relief.
bool meetsSolid(OwnRay own, Stone stone, float most)
{
    float3 half_size = 0.5 * own.block.size - solidDepth(stone);
    if (any(half_size <= 0.0)) return false;
    float3 safe = select(abs(own.way) < 1e-9, float3(1e-9), own.way);
    float3 a = (-half_size - own.from) / safe, b = (half_size - own.from) / safe;
    float3 near = min(a, b), far = max(a, b);
    return max(0.0, max(near.x, max(near.y, near.z))) < min(most, min(far.x, min(far.y, far.z)));
}

#if SHAPES
// ------------------------------------------------------------------------------ shapes

// Where the ray at hand comes from, if it goes on from a hit: this body it has just come into, or just left. A body is
// convex, so whoever has left it on a straight line never meets it again; and whoever is in it meets its way out,
// however near that is. No place has to be moved off a surface for this.
static uint comes_from = NO_PIECE;
static bool comes_inside = false;

// Bevels finer than this part of a pixel are left away.
static const float LEAST_BEVEL = 0.25;

// The body of a row and what is known of it before its planes are asked.
struct Shaped
{
    OwnRay own;
    ShapeRest shape;
    Stone stone;
    Edges edges;
    float depth;         // of the relief
    float near;
    // A part of another body lies in the space of the whole, and all above is that of the whole. Only the faces along
    // which it was cut are its own.
    bool is_part;
    ShapeRest part;
    float3 part_half;
    float3 part_place;
};

// Cut face `i` of a part in the space of the whole.
float4 cutFaceOf(Shaped s, uint i)
{
    float4 f = faceOf(s.part, i, s.part_half);
    f.w += dot(f.xyz, s.part_place);
    return f;
}

void clipPart(Shaped s, inout Clip c)
{
    if (!s.is_part) return;
    for (uint left = s.part.cut; left != 0 && !misses(c); left &= left - 1) clipBy(c, cutFaceOf(s, firstbitlow(left)));
}

// Deeper than this under all planes a body is solid, whatever its relief does; and so much deeper under an edge that
// breaks. `bodyDistance` has the 1.7.
float solidUnder(Shaped s)
{
    Stone relief = s.stone;
    relief.chip_depth = 0.0;
    return solidDepth(relief);
}

float breaksUnder(Shaped s) { return 1.7 * s.stone.chip_depth; }

Shaped shapedAt(Ray ray, uint row, bool at_rest, uint object)
{
    Shaped s;
    s.own = ownRay(ray, row, at_rest);
    s.shape = shapes[shape_of[storedRow(row)]];
    s.stone = stones[object];
    s.near = roundingAt(ray.from, ray.travelled);
    s.is_part = s.shape.whole != NO_PART;
    s.part = s.shape;
    s.part_half = 0.5 * s.own.block.size;
    s.part_place = float3(0.0);
    if (s.is_part)
    {
        // into the space of the whole; a part that is smaller than it was makes its whole smaller
        float3 now = s.own.block.size / s.part.part_size;
        s.part_place = s.part.place * now;
        s.shape = shapes[s.part.whole];
        s.own.from += s.part_place;
        s.own.block.to_anchor -= s.part_place;
        s.own.block.size = s.part.whole_size * now;
        if (s.part.whole == 0)
        {
            // the way of nearestBoxes: bevels and chips are part of the relief
            s.own.block.cut_box = true;
            s.edges = { 0.0, 0.0, 0.0 };
            s.depth = depths[object];
            return s;
        }
    }
    s.own.block.shaped = true;
    s.edges = edgesOf(s.shape, s.stone, s.own.block.size);
    s.stone.chip_depth = s.edges.chip_depth;
    s.stone.bevel = 0.0;     // bevels are planes here
    // a thin plate is not carved through: its relief is no deeper than leaves it a middle
    float3 half_size = 0.5 * s.own.block.size;
    float thick = thickness(s.shape, half_size), deep = solidUnder(s);
    if (deep > 0.6 * thick)
    {
        float less = 0.6 * thick / deep;
        s.stone.hew_depth *= less;
        s.stone.layer_depth *= less;
        s.stone.grain_depth *= less;
        s.stone.pit_depth *= less;
    }
    s.depth = solidUnder(s) + breaksUnder(s) > 0.0 ? depths[object] : 0.0;
    return s;
}

// Which edges and corners can cut off one of two places on the ray?
Near nearAt(Shaped s, float t, float end, float2 reach, out Near at_end)
{
    float3 half_size = 0.5 * s.own.block.size, a = s.own.from + s.own.way * t, b = s.own.from + s.own.way * end;
    Near at_start = { 0, 0 };
    at_end = at_start;
    for (uint i = 0; i < s.shape.faces; i++)
    {
        float4 f = faceOf(s.shape, i, half_size);
        nearTo(at_start, i, dot(f.xyz, a) - f.w, reach);
        nearTo(at_end, i, dot(f.xyz, b) - f.w, reach);
    }
    return at_start;
}

bool canCut(uint mask, Near a, Near b)
{
    // edges stand before the corners, and have two bits
    bool corner = countbits(mask) > 2;
    return (mask & (corner ? a.corner : a.edge)) == mask || (mask & (corner ? b.corner : b.edge)) == mask;
}

// The way of the ray through the body. `edges`: with bevels and broken corners. `in_by`: with all planes but cut faces moved inward.
Clip clipShape(Shaped s, bool edges, float in_by, Clip c)
{
    float3 half_size = 0.5 * s.own.block.size;
    for (uint i = 0; i < s.shape.faces && !misses(c); i++)
    {
        float4 f = faceOf(s.shape, i, half_size);
        if (!isCutFace(s.shape, i)) f.w -= in_by;
        clipBy(c, f);
    }
    if (!edges || misses(c)) return c;
    // A plane changes the way between two places only if it cuts off one of them.
    Near b, a = nearAt(s, max(c.enter, 0.0), max(c.leave, 0.0), reachOf(s.edges, in_by) + 2.0 * s.near, b);
    for (uint k = 0; k < s.shape.cuts && !misses(c); k++)
    {
        float4 f;
        if (!canCut(shape_cuts[s.shape.first_cut + k].mask, a, b)) continue;
        if (!cutOf(s.shape, k, half_size, s.own.block.seed, s.edges, f)) continue;
        f.w -= in_by;
        clipBy(c, f);
    }
    return c;
}

bool showsEdges(Shaped s, float pixel) { return max(s.edges.bevel, 0.5 * s.edges.chip_depth) > LEAST_BEVEL * pixel; }

static float near_worth[MOST_NEAR];

// Keeps a plane for a march if the ray comes near enough to it; without room, instead of the one that is farthest away.
void keep(Shaped s, float4 plane, float close, float deep, bool cut = false)
{
    if (close <= -deep) return;
    uint place = near_count;
    if (near_count < MOST_NEAR) near_count++;
    else
    {
        place = 0;
        for (uint j = 1; j < MOST_NEAR; j++) if (near_worth[j] < near_worth[place]) place = j;
        if (near_worth[place] >= close) return;
    }
    near_planes[place] = plane;
    near_cut = near_cut & ~(1u << place) | uint(cut) << place;
    near_lines[place] = float2(dot(plane.xyz, s.own.from) - plane.w, dot(plane.xyz, s.own.way));
    near_worth[place] = close;
}

// Keeps the planes that a march from `t` to `end` can meet: those it comes nearer to than the relief is deep, `more` for
// the fineness of its steps.
void gather(Shaped s, float t, float end, float more)
{
    float deep = solidUnder(s) + more, broken = deep + breaksUnder(s);
    float3 half_size = 0.5 * s.own.block.size, a = s.own.from + s.own.way * t, b = s.own.from + s.own.way * end;
    uint seed = s.own.block.seed;
    float2 reach = reachOf(s.edges, deep);
    Near at_start = { 0, 0 }, at_end = { 0, 0 };
    uint breaks_start = 0, breaks_end = 0;
    near_count = 0;
    near_cut = 0;
    nick_count = 0;
    for (uint i = 0; i < s.shape.faces; i++)
    {
        float4 f = faceOf(s.shape, i, half_size);
        float ahead = dot(f.xyz, a) - f.w, behind = dot(f.xyz, b) - f.w;
        all_faces[i] = f;
        nearTo(at_start, i, ahead, reach);
        nearTo(at_end, i, behind, reach);
        if (ahead > -2.0 * broken) breaks_start |= 1u << i;
        if (behind > -2.0 * broken) breaks_end |= 1u << i;
        keep(s, f, max(ahead, behind), deep, isCutFace(s.shape, i));
    }
    for (uint k = 0; k < s.shape.cuts; k++)
    {
        ShapeCut c = shape_cuts[s.shape.first_cut + k];
        float4 one = all_faces[c.faces & 255], two = all_faces[c.faces >> 8 & 255], f;
        bool corner = c.faces >> 16 != 255;
        if (!corner && nick_count < MOST_NICKS && breaks(k, seed, s.edges)
            && ((breaks_start & c.mask) == c.mask || (breaks_end & c.mask) == c.mask) && edgeOf(one, two, f)
            && max(dot(f.xyz, a), dot(f.xyz, b)) - f.w > -broken) nicks[nick_count++] = f;
        if (!canCut(c.mask, at_start, at_end) || !isCut(c, k, seed, s.edges)) continue;
        if (cutBetween(one, two, corner ? all_faces[c.faces >> 16] : float4(0.0), c, k, half_size, seed, s.edges, f))
            keep(s, f, max(dot(f.xyz, a), dot(f.xyz, b)) - f.w, deep);
    }
}

// What is left of the relief of a stone.
void fade(inout Stone s, float forms, float nicks)
{
    s.hew_depth *= forms;
    s.layer_depth *= forms;
    s.grain_depth *= forms;
    s.pit_depth *= forms;
    s.chip_depth *= nicks;
}

// What the planes alone say of a body.
struct Meeting
{
    bool met;
    bool known;          // it is the body the ray comes from
    bool walks;          // the hit lies somewhere behind the planes; only a walk can tell where
    float forms;         // share of the facets and the grain that is shape at this distance
    float nicks;         // the same of what is broken from the edges
    float inset;         // how far the body is set into its faces
    float pixel;
    Clip clip;
    float3 face;         // of the whole, where the ray comes in
};

// Is one of the edges that break so near to a place on the skin that the place may be gone?
bool atBreak(Shaped s, float3 p, float deep)
{
    if (deep <= 0.0 || s.edges.chip_share <= 0.0) return false;
    float3 half_size = 0.5 * s.own.block.size;
    uint near = 0;
    for (uint i = 0; i < s.shape.faces; i++)
    {
        float4 f = faceOf(s.shape, i, half_size);
        if (dot(f.xyz, p) - f.w > -2.0 * deep) near |= 1u << i;
    }
    for (uint k = 0; k < s.shape.cuts; k++)
    {
        ShapeCut c = shape_cuts[s.shape.first_cut + k];
        float4 f;
        if ((near & c.mask) != c.mask || c.faces >> 16 != 255 || !breaks(k, s.own.block.seed, s.edges)) continue;
        if (edgeOf(faceOf(s.shape, c.faces & 255, half_size), faceOf(s.shape, c.faces >> 8 & 255, half_size), f)
            && dot(f.xyz, p) - f.w > -deep) return true;
    }
    return false;
}

// Facets and grain finer than a pixel are no shape any more: the look draws them as shade. Then the planes are the
// answer, but where an edge is broken. All of it fades from two pixels to one, so nothing jumps when the camera comes
// near; and the body stays set in while its facets fade, or it would grow into its neighbours.
Meeting meetShape(Shaped s, Ray ray, bool known)
{
    Meeting m;
    float reach = stone_reach(s.stone);
    m.known = known;
    m.clip = startClip(s.own.from, s.own.way, s.near);
    m.clip.inside = known;
    m.clip = clipShape(s, false, 0.0, m.clip);
    // a part sees the pixel its whole would see, so nothing changes when a body is taken apart
    m.pixel = params.pixel * (ray.travelled + max(m.clip.enter, 0.0));
    m.face = m.clip.enter < 0.0 ? m.clip.out_normal : m.clip.in_normal;
    clipPart(s, m.clip);
    if (s.own.block.cut_box)
    {
        m.forms = carvedShare(s.depth, m.pixel);
        m.nicks = 0.0;
        m.inset = 0.0;
        m.walks = !known && m.forms > 0.0;
        m.met = !misses(m.clip);
        return m;
    }
    m.forms = carvedShare(reach, m.pixel);
    m.nicks = carvedShare(s.depth, m.pixel);
    m.inset = reach * m.nicks;
    m.walks = !known && m.forms > 0.0;
    m.met = !misses(m.clip);
    // a walk along the relief asks for the edges itself, and may begin at the faces
    if (!m.met || m.walks) return m;
    bool edges = showsEdges(s, m.pixel);
    if (edges || m.inset > 0.0)
    {
        Clip c = startClip(s.own.from, s.own.way, s.near);
        c.inside = known;
        Clip faces = m.clip;
        m.clip = clipShape(s, edges, m.inset, c);
        clipPart(s, m.clip);
        m.met = !misses(m.clip);
        bool out_there = known || m.clip.enter < 0.0;
        float3 p = s.own.from + s.own.way * (out_there ? m.clip.leave : m.clip.enter);
        float deep = 1.7 * s.stone.chip_depth * m.nicks + m.inset;
        if (m.met && !known && atBreak(s, p, deep)) { m.walks = true; m.clip = faces; }
    }
    return m;
}

// How far the ray goes at most before it meets a body that carries a relief; 1e30 if it may go past. A ray that starts
// between the planes may be in the stone already. Then it meets the way out, wherever the solid middle begins.
float surelyMet(Shaped s, Meeting m)
{
    // so far under all faces neither relief nor break nor bevel reaches, see `cutOf`
    float deep = solidUnder(s) + max(breaksUnder(s), 2.5 * s.edges.bevel);
    Clip solid = clipShape(s, false, deep, startClip(s.own.from, s.own.way, s.near));
    clipPart(s, solid);
    if (misses(solid)) return 1e30;
    return m.clip.enter < 0.0 ? m.clip.leave : max(solid.enter, 0.0);
}

// Takes a hit if it is nearer than the best so far.
void take(inout Found best, Shaped s, uint row, bool at_rest, float t, float3 normal, bool leaves)
{
    float3 way = s.own.way;
    // where two bodies touch, the way out of the one is told before the way into the other
    float slack = 2.0 * s.near / max(abs(dot(normal, way)), 0.05);
    bool nearer = t < best.t;
    if (best.row != NO_PIECE && leaves != best.leaves) nearer = t < best.t + (leaves ? slack : -slack);
    if (!nearer) return;
    // whoever reads the hit tells way in and way out by the side of the normal
    float3 out_way = leaves ? way : -way;
    float side = dot(normal, out_way);
    best.normal = side < 1e-4 ? normalize(normal + out_way * (2e-4 - side)) : normal;
    best.t = t;
    best.row = row;
    best.at_rest = at_rest;
    best.leaves = leaves;
}

static const uint MOST_WAITING = 6;

// The order in which bodies wait: by where they begin, and those that begin at one place, as all do that hold the start
// of the ray, by their row.
bool comesFirst(float t, uint row, float other_t, uint other_row) { return t < other_t || (t == other_t && row < other_row); }

// The nearest shape before `best`. `kind`: 0 of those that fly, 1 of those that lie, 3 of those that light does not notice.
//
// Every box on the way is asked in any order, but only for the planes of its body. Where they are the whole answer it is
// taken at once. Bodies that carry their relief wait, the nearest first, until all boxes are asked; then a ray walks along
// one relief, seldom along two. The solid middle of a waiting body already ends the search behind it.
//
// The search ends one box behind the best answer, not at it: a body in whose box the ray starts shows only the far side
// of that box.
void nearestShapes(uint kind, Ray ray, bool any, inout Found best, inout Carving carving)
{
    bool at_rest = kind == 1;
    // bodies that come before this one have been walked along
    float done_t = 0.0;
    uint done_row = 0;
    for (uint round = 0; round < 8; round++)
    {
        float waiting_t[MOST_WAITING];
        uint waiting_row[MOST_WAITING], waiting_object[MOST_WAITING];
        uint waiting = 0;
        float end = best.t, left_t = 1e30;      // the first body for which there was no room
        uint left_row = NO_PIECE;
        RayDesc desc = { ray.from, 0.0, ray.way, end + params.widest };
        RayQuery<RAY_FLAG_NONE> q;
        if (kind == 0) q.TraceRayInline(flying, RAY_FLAG_CULL_OPAQUE, seen_by, desc);
        else if (kind == 1) q.TraceRayInline(landed, RAY_FLAG_CULL_OPAQUE, seen_by, desc);
        else q.TraceRayInline(unlit, RAY_FLAG_CULL_OPAQUE, seen_by, desc);
        uint4 asked = uint4(NO_PIECE);
        while (q.Proceed())
        {
            uint row = rowMet(q.CandidateInstanceID(), q.CandidatePrimitiveIndex());
            bool known = row == comes_from;
#if LETTERS || FORMS
            // these are not convex: whoever has left one may meet it again
            if (shape_of[storedRow(row)] >> 31 != 0)
            {
                if (!all(asked != row)) continue;
                asked = uint4(row, asked.xyz);
                Shaped s = {};
                s.own = ownRay(ray, row, at_rest);
                s.near = roundingAt(ray.from, ray.travelled);
                float3 size = s.own.block.size;
                Walked m = {};
#if LETTERS
                if (isLetters(shape_of[storedRow(row)]))
                    m = walkTo(wordOf(shape_of[storedRow(row)], size), s.own.from, s.own.way, end, ray.travelled, params.pixel, known, comes_inside);
#endif
#if FORMS
                if (isForm(shape_of[storedRow(row)]))
                    m = walkTo(formOf(shape_of[storedRow(row)], size, s.own.block.seed), s.own.from, s.own.way, end, ray.travelled, params.pixel, known, comes_inside);
#endif
                carving.any = carving.any || m.asked;
                carving.ran_out = carving.ran_out || m.ran_out;
                if (m.hit) take(best, s, row, at_rest, m.t, m.normal, m.leaves);
                if (any && best.row != NO_PIECE) return;
                end = min(end, best.t);
                continue;
            }
#endif
            if (all(asked != row) && !(known && !comes_inside))
            {
                asked = uint4(row, asked.xyz);
                uint object = objectMet(row, candidateObjectInScene(q, kind));
                Shaped s = shapedAt(ray, row, at_rest, object);
                Meeting m = meetShape(s, ray, known);
                if (m.met && !m.walks)
                {
                    bool leaves = known || m.clip.enter < 0.0;
                    take(best, s, row, at_rest, leaves ? max(m.clip.leave, 0.0) : m.clip.enter, leaves ? m.clip.out_normal : m.clip.in_normal, leaves);
                    if (any && best.row != NO_PIECE) return;
                    end = min(end, best.t);
                }
                else if (m.met)
                {
                    float t = max(m.clip.enter, 0.0);
                    if (t < end && !comesFirst(t, row, done_t, done_row))
                    {
                        end = min(end, surelyMet(s, m));
                        if (any && end < ray.farthest)
                        {
                            // whoever only asks whether something is there need not know where
                            best.row = row;
                            return;
                        }
                        // into its place in the row; if there is no room, the farthest stays out
                        uint place = waiting;
                        if (waiting < MOST_WAITING) waiting++;
                        else
                        {
                            place--;
                            bool stays_out = comesFirst(waiting_t[place], waiting_row[place], t, row);
                            float out_t = stays_out ? t : waiting_t[place];
                            uint out_row = stays_out ? row : waiting_row[place];
                            if (comesFirst(out_t, out_row, left_t, left_row)) { left_t = out_t; left_row = out_row; }
                            if (stays_out) continue;
                        }
                        while (place > 0 && comesFirst(t, row, waiting_t[place - 1], waiting_row[place - 1]))
                        {
                            waiting_t[place] = waiting_t[place - 1];
                            waiting_row[place] = waiting_row[place - 1];
                            waiting_object[place] = waiting_object[place - 1];
                            place--;
                        }
                        waiting_t[place] = t;
                        waiting_row[place] = row;
                        waiting_object[place] = object;
                    }
                }
            }
            if (q.CandidateTriangleRayT() >= end + params.widest) q.CommitNonOpaqueTriangleHit();
        }
        for (uint i = 0; i < waiting && waiting_t[i] < best.t; i++)
        {
            Shaped s = shapedAt(ray, waiting_row[i], at_rest, waiting_object[i]);
            Meeting m = meetShape(s, ray, false);
            float from = max(m.clip.enter, 0.0), to = min(m.clip.leave, best.t);
            if (!m.met || from >= to) continue;
            float share = 1.0;
            near_count = 0;
            near_cut = 0;
            if (s.own.block.cut_box) share = m.forms;
            else
            {
                fade(s.stone, m.forms, m.nicks);
                body_inset = m.inset;
                gather(s, from, to, 0.001 + m.pixel + m.inset);
            }
            for (uint left = s.is_part ? s.part.cut : 0; left != 0; left &= left - 1) keep(s, cutFaceOf(s, firstbitlow(left)), 1e9, 0.0, true);
            float3 normal = m.clip.enter < 0.0 ? m.clip.out_normal : m.clip.in_normal;
            if (s.is_part) normal = m.face;
            Carved d = carve(s.own.block, s.stone, share, m.pixel, s.own.from, s.own.way, from, to, normal, any);
            carving.any = true;
            carving.ran_out = carving.ran_out || d.ran_out;
            if (!d.hit) continue;
            take(best, s, waiting_row[i], at_rest, d.t, d.normal, d.leaves);
            if (any) return;
        }
        if (left_t >= best.t) return;
        // more bodies than places, and the ray went past the relief of all of them
        done_t = left_t;
        done_row = left_row;
    }
    carving.ran_out = true;
}
#endif

// For rays that only ask whether something stands in the way: 0 no, 1 yes, 2 only the relief can
// tell. Boxes come in any order, and most stones in the way are met in their solid middle, so
// only rays that graze stones and nothing else have to walk along a relief.
uint anyPiece(RaytracingAccelerationStructure pieces, bool at_rest, Ray ray)
{
    RayDesc desc = { ray.from, 0.0, ray.way, ray.farthest };
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    q.TraceRayInline(pieces, RAY_FLAG_NONE, seen_by, desc);
    uint answer = 0, seen_row = NO_PIECE;
    while (q.Proceed())
    {
        uint row = rowMet(q.CandidateInstanceID(), q.CandidatePrimitiveIndex());
        if (row == seen_row) continue;
        seen_row = row;
        uint object = objectMet(row, candidateObjectInScene(q, at_rest ? 1u : (params.only_unlit != 0 ? 3u : 0u)));
#if SHAPES
        // shapes are searched by nearestShapes, which ends as soon as one is surely met
        if (shape_of[storedRow(row)] != 0 && params.only_unlit == 0) continue;
#endif
        float depth = depths[object];
        bool plain = carvedShare(depth, params.pixel * (ray.travelled + q.CandidateTriangleRayT())) <= 0.0;
        if (plain || meetsSolid(ownRay(ray, row, at_rest), stones[object], ray.farthest)) { answer = 1; q.Abort(); break; }
        answer = 2;
    }
    return answer;
}

// The nearest piece before `ray.farthest`. The hardware finds the box. Far away the box is the
// answer. Near by the ray goes on along the relief in the box, and when it comes out again
// without a hit, or another box begins before that hit, the next box is asked.
//
// Flying and landed pieces go through the same lines, one after the other: the relief is long, and
// neighbours that stand in two copies of it wait for each other.
//
// What light does not notice comes last, and lies in a structure of its own. The build of a structure decides which of
// two stones that share a face is met, and a walk along a relief ends at the nearest thing found so far. So a flake of
// snow changes no bit of a stone behind it, and whoever has kept the stone need not know of the flake.
#if SHAPES
Found nearestBoxes(Ray ray, bool any, Found best, inout Carving carving)
{
#else
Found nearestPieces(Ray ray, bool any, inout Carving carving)
{
    Found best = NOTHING_YET;
#endif
    bool at_rest = params.has_flying == 0, last = at_rest && params.has_landed == 0;
    bool lone = params.has_unlit != 0 && seen_by != params.seen_dull;
    if (last) { if (!lone) return best; at_rest = false; }
    float start = 0.0;
    uint passed = NO_PIECE, event = 0;
    while (true)
    {
        RayDesc desc = { ray.from, start, ray.way, best.t };
#if SHAPES || CUTS
        RayQuery<RAY_FLAG_NONE> q;
#else
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
#endif
        if (at_rest) q.TraceRayInline(landed, ONLY_BOXES, SEEN_BY, desc);
        else if (last) q.TraceRayInline(unlit, ONLY_BOXES, SEEN_BY, desc);
        else q.TraceRayInline(flying, ONLY_BOXES, SEEN_BY, desc);
#if CUTS
        while (q.Proceed())
            if (isMesh(rowMet(q.CandidateInstanceID(), q.CandidatePrimitiveIndex())) && CUT_THERE(q, at_rest)) q.CommitNonOpaqueTriangleHit();
#else
        q.Proceed();
#endif
        bool done = q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
        if (!done)
        {
            uint row = rowMet(q.CommittedInstanceID(), q.CommittedPrimitiveIndex());
#if MESHES
            if (isMesh(row))
            {
                best.t = q.CommittedRayT();
                best.row = row;
                best.at_rest = at_rest;
#if SHAPES
                best.leaves = false;
#endif
                best.triangle = q.CommittedPrimitiveIndex();
#if CUTS
                if (q.CommittedGeometryIndex() != 0) best.triangle += meshOf(row).solid;
#endif
                best.shares = q.CommittedTriangleBarycentrics();
                if (any) return best;
                done = true;
            }
            else
            {
#endif
            uint object = objectMet(row, committedObjectInScene(q, at_rest ? 1u : (last ? 3u : 0u)));
            float depth = depths[object], way_there = ray.travelled + q.CommittedRayT();
            bool plain = carvedShare(depth, params.pixel * way_there) <= 0.0;
            if (plain && any)
            {
                best.row = row;
                return best;
            }
            OwnRay own = ownRay(ray, row, at_rest);
            // the unit box has two triangles for each side: -x +x -y +y -z +z
            uint side = sideMet(q.CommittedPrimitiveIndex()), axis = side / 2;
            float3 face = float3(0.0), half_size = 0.5 * own.block.size;
            face[axis] = (side & 1) != 0 ? 1.0 : -1.0;
            if (plain)
            {
                float t = max((face[axis] * half_size[axis] - own.from[axis]) / own.way[axis], 0.0);
                best.t = min(t, best.t);
                best.row = row;
                best.at_rest = at_rest;
                best.normal = face;
                done = true;
            }
            else
            {
                if (row != passed)
                {
                    passed = row;
                    float3 safe = select(abs(own.way) < 1e-9, float3(1e-9), own.way);
                    float3 a = (-half_size - own.from) / safe, b = (half_size - own.from) / safe;
                    float3 near = min(a, b), far = max(a, b);
                    float enter = max(0.0, max(near.x, max(near.y, near.z)));
                    float leave = min(best.t, min(far.x, min(far.y, far.z)));
                    float pixel = params.pixel * (ray.travelled + enter);
                    Carved c = carve(own.block, stones[object], carvedShare(depth, pixel), pixel, own.from, own.way, enter, leave, face, any);
                    carving.any = true;
                    carving.ran_out = carving.ran_out || c.ran_out;
                    if (c.hit && c.t < best.t)
                    {
                        best.t = c.t;
                        best.row = row;
                        best.at_rest = at_rest;
                        best.normal = c.normal;
                        if (any) return best;
                    }
                }
                start = q.CommittedRayT() * (1.0 + 5e-7) + 1e-5;
                done = start >= best.t;
                if (!done && ++event == 48) { carving.ran_out = true; done = true; }
            }
#if MESHES
            }
#endif
        }
        if (!done) continue;
        if (!last && !at_rest && params.has_landed != 0) at_rest = true;
        else
        {
            if (last || !lone) return best;
            last = true;
            at_rest = false;
        }
        start = 0.0;
        passed = NO_PIECE;
        event = 0;
    }
}

#if SHAPES
// Shapes that fly, shapes that lie, boxes, and at last shapes that light does not notice. All shapes go through the same
// lines, because neighbours that stand in two copies of a long search wait for each other.
// `boxes`: whoever knows already that no box is in the way leaves them out.
Found nearestOf(Ray ray, bool any, bool boxes, inout Carving carving)
{
    Found best = NOTHING_YET;
    for (uint kind = 0; kind < 4; kind++)
    {
        if (kind == 0 && params.has_flying == 0) continue;
        if (kind == 1 && params.has_landed == 0) continue;
        if (kind == 2)
        {
            if (boxes) best = nearestBoxes(ray, any, best, carving);
        }
        else if (kind != 3 || (params.has_unlit != 0 && seen_by != params.seen_dull)) nearestShapes(kind, ray, any, best, carving);
        if (any && best.row != NO_PIECE) return best;
    }
    return best;
}

Found nearestPieces(Ray ray, bool any, inout Carving carving) { return nearestOf(ray, any, params.has_boxes != 0, carving); }
#endif

// ------------------------------------------------------------------------------ planes

// The top of the plane's box, seen from both sides.
bool meetPlane(PlaneRest plane, Ray ray, float most, out float t)
{
    if ((plane.seen & seen_by) == 0) { t = most; return false; }
    float3 from = rotateBack(plane.turn, ray.from - plane.middle), way = rotateBack(plane.turn, ray.way);
    t = (0.5 * plane.size.z - from.z) / way.z;
    float2 place = from.xy + way.xy * t;
    return way.z != 0.0 && t > 0.0 && t < most && all(abs(place) <= 0.5 * plane.size.xy);
}

// ------------------------------------------------------------------------------ the field

#if FIELD
FilmMoment momentNow()
{
    FilmMoment moment = { params.tick, params.frame };
    return moment;
}

struct Marched
{
    bool hit;
    bool started;
    bool ran_out;
    float t;
};

// Goes along the ray by the distance to the field until the sign changes, then finds the
// place between the last two. So a hit is a place where the surface was really passed, not a place near it.
Marched march(Ray ray, float most)
{
    Marched m = { false, false, false, 0.0 };
    float3 a = (params.field_low - ray.from) / ray.way, b = (params.field_high - ray.from) / ray.way;
    float3 near = min(a, b), far = max(a, b);
    for (uint i = 0; i < 3; i++)
        if (ray.way[i] == 0.0)
        {
            bool within = ray.from[i] >= params.field_low[i] && ray.from[i] <= params.field_high[i];
            near[i] = within ? -1e30 : 1e30;
            far[i] = 1e30;
        }
    float t = max(0.0, max(near.x, max(near.y, near.z)));
    float end = min(most, min(far.x, min(far.y, far.z)));
    if (t >= end) return m;
    m.started = true;

    FilmMoment moment = momentNow();
    // The function of the film stands here once, though it is asked for three reasons: the driver writes out every place
    // where it stands, and that took most of the time a film needed to start.
    uint asks = 0;                      // 0: the start, 1: a step, 2: a closer look
    bool live = true;
    float ask = t, side = 1.0, d = 0.0, last = 0.0, shortest = 0.0, before = t;
    uint i = 0, k = 0;
    [loop] while (true)
    {
        FieldPoint field_sample = fieldAt(ray.from + ray.way * ask, moment);
        float there = field_sample.distance;
#if FIELD_MASK
        live = field_sample.object != 0u;
#endif
        if (asks == 0)
        {
            if (there < 0.0 && t > 0.0)      // the field sticks out of its box: show it cut, not hollow
            {
                m.hit = true;
                m.t = t;
                return m;
            }
            side = there < 0.0 ? -1.0 : 1.0; // a start inside looks for the way out
            d = there * side;
            asks = 1;
        }
        else
        {
            there *= side;
            if (asks == 1)
            {
                d = there;
                if (d < 0.0) { asks = 2; k = 0; }
            }
            else
            {
                if (there < 0.0) { t = ask; d = there; } else { before = ask; last = there; }
                k++;
            }
            if (asks == 2)
            {
                // after a long step, which only a field makes that promises too much, look closer
                if (k < 24 && t - before > 5.0 * shortest) { ask = 0.5 * (before + t); continue; }
                m.hit = true;
                m.t = before + (t - before) * last / (last - d);     // the last bit is straight
                return m;
            }
            i++;
        }
        if (i >= params.steps) break;
        if (t >= end) return m;
        before = t;
        // At least a tenth of a pixel of a normal lens, and up to a whole one for a ray that
        // runs along the surface for long. Only a corner thinner than this can be stepped over.
        float patience = clamp(exp2((float(i) - 64.0) / 32.0), 1.0, 10.0);
        last = d;
        shortest = patience * max(1e-4, 3e-5 * (ray.travelled + t));
        t = min(t + max(d, shortest), end);
        ask = t;
    }
    if (t >= end) return m;
    // Out of steps. Within some pixels of the surface it counts as met: a wrong hit there is
    // less bad than a hole.
    m.ran_out = true;
    m.hit = live && d < 0.001 + 0.002 * (ray.travelled + t);
    m.t = t;
    return m;
}

float3 fieldNormal(float3 place, float way_length)
{
    float3 size = abs(place);
    float e = max(max(5e-4, 1.5e-4 * way_length), 1e-5 * max(size.x, max(size.y, size.z)));
    FilmMoment moment = momentNow();
    float3 slope = float3(0.0);
    // the corners of a tetrahedron; there are always more steps than four, but the driver cannot know it and write the
    // function out four times
    [loop] for (uint i = 0; i < min(4, params.steps); i++)
    {
        float3 to = float3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, i == 0 || i == 3 ? 1.0 : -1.0);
        slope += to * fieldAt(place + to * e, moment).distance;
    }
    float length2 = dot(slope, slope);
    return length2 > 0.0 ? slope / sqrt(length2) : float3(0, 0, 1);
}
#endif
