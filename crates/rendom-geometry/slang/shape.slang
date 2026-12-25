// A convex body inside the box of a piece: a few planes, and what the seed takes off its edges and corners.
// Included by world.slang, and only when a film has shapes. rendom-core/src/shape.rs finds the edges once.
import random;

struct ShapeRest
{
    uint first_face;
    uint faces;
    uint first_cut;
    uint cuts;
    float inner;         // radius of a ball inside the body, when its box runs from -1 to 1
    float bevel;         // below 0: that of the stone; so for the next two
    float chip_depth;
    float chip_share;
    uint cut;            // one bit for each face that is a cut: it stays flat, and nothing is set in there
    uint thin;           // with cut faces: the two outer ones between which it is thinnest, 8 bits each; 0xffff: none
    uint whole;          // NO_PART, or the number of the shape this one is a part of; 0: a box
    float3 place;        // from the middle of the whole to that of the part, in metres
    float3 whole_size;
    float3 part_size;    // of the box around the part
};
static const uint NO_PART = 0xffffffffu;

// An edge (two faces) or a corner (three) that the seed may take off.
struct ShapeCut
{
    uint faces;          // three numbers of 8 bits; the third is 255 for an edge
    float3 at;           // middle of the edge, in the box from -1 to 1
    float3 along;        // from there to one end
    uint mask;           // one bit for each of its faces
};

StructuredBuffer<uint> shape_of;          // for each row 0: a box, else a number in `shapes`
StructuredBuffer<ShapeRest> shapes;
StructuredBuffer<float4> shape_faces;     // in the box from -1 to 1: inside where dot(n, p) <= w
StructuredBuffer<ShapeCut> shape_cuts;

// What the seed does to the edges of one piece, in metres.
struct Edges
{
    float bevel;
    float chip_depth;
    float chip_share;
};

Edges edgesOf(ShapeRest shape, Stone stone, float3 size)
{
    Edges e;
    e.bevel = shape.bevel < 0.0 ? stone.bevel : shape.bevel;
    e.chip_depth = shape.chip_depth < 0.0 ? stone.chip_depth : shape.chip_depth;
    e.chip_share = shape.chip_share < 0.0 ? stone.chip_share : shape.chip_share;
    // however small the body is, its middle stays
    float most = 0.5 * shape.inner * min(size.x, min(size.y, size.z));
    e.bevel = min(e.bevel, 0.4 * most);
    e.chip_depth = min(e.chip_depth, 0.5 * most);
    return e;
}

// A face in metres from the middle of the box: direction and distance. The body is stretched like its box, so a
// slanted face turns, and its direction has to be measured anew.
float4 faceOf(ShapeRest shape, uint i, float3 half_size)
{
    float4 f = shape_faces[shape.first_face + i];
    float3 n = f.xyz / half_size;
    return float4(n, f.w) / length(n);
}

bool isCutFace(ShapeRest shape, uint i) { return (shape.cut >> i & 1) != 0; }

// Half of what a relief must leave a middle of. A cut face does not count: behind it the stone goes on.
float thickness(ShapeRest shape, float3 half_size)
{
    if (shape.cut == 0) return shape.inner * min(half_size.x, min(half_size.y, half_size.z));
    if (shape.thin == 0xffff) return 1e9;
    return 0.5 * (faceOf(shape, shape.thin & 255, half_size).w + faceOf(shape, shape.thin >> 8, half_size).w);
}

// Five chances of an edge or corner, each of 64 steps, out of one random number.
struct Chances { uint bits; };
Chances chancesOf(uint seed, uint cut) { return { randomOfElement(seed, 5000 + cut) }; }
float chance(Chances c, uint which) { return float(c.bits >> 6 * which & 63) / 64.0; }

// The faces that a place is near to, as bits. A plane that takes something off can only cut off a place that is this
// near to all the faces that meet there, so most of them need not be calculated.
struct Near
{
    uint edge;
    uint corner;
};

// How near: `edge` and `corner` follow from the numbers in `cutBetween`. `more`: for planes moved inward by this.
float2 reachOf(Edges e, float more) { return float2(5.1 * e.bevel, 5.1 * e.chip_depth) + float2(2.0, 5.1) * more; }

void nearTo(inout Near near, uint face, float ahead, float2 reach)
{
    if (ahead > -reach.x) near.edge |= 1u << face;
    if (ahead > -reach.y) near.corner |= 1u << face;
}

// Is this an edge that breaks here and there?
bool breaks(uint i, uint seed, Edges e) { return e.chip_depth > 0.0 && chance(chancesOf(seed, i), 3) < e.chip_share; }

// The plane through an edge that looks straight outward. False: there is no edge between faces that are nearly one, and
// none that can break of a knife.
bool edgeOf(float4 a, float4 b, out float4 plane)
{
    float size = length(a.xyz + b.xyz);
    plane = (a + b) / max(size, 0.2);
    return size > 0.2 && size < 1.93;
}

// Does the seed take something off here? It is asked before the plane is calculated, for most corners stay whole.
bool isCut(ShapeCut c, uint i, uint seed, Edges e)
{
    if (c.faces >> 16 == 255) return e.bevel > 0.0;
    return e.chip_depth > 0.0 && chance(chancesOf(seed, i), 0) < 0.7 * e.chip_share;
}

// The plane that takes off an edge or a corner, between faces a, b and, at a corner, d. False: nothing is taken off here.
//
// The width of a bevel differs from edge to edge and from one end of an edge to the other. A corner is broken off a
// few pieces only. Nothing is ever added, so the body stays inside its faces.
bool cutBetween(float4 a, float4 b, float4 d, ShapeCut c, uint i, float3 half_size, uint seed, Edges e, out float4 plane)
{
    Chances own = chancesOf(seed, i);
    plane = float4(0.0);
    if (c.faces >> 16 != 255)
    {
        // a break leans to one of the faces, but never out of the cone between them
        float3 w = 0.75 + 0.5 * float3(chance(own, 1), chance(own, 2), chance(own, 3));
        float4 sum = w.x * a + w.y * b + w.z * d;
        float size = length(sum.xyz);
        if (size < 0.2) return false;
        plane = sum / size;
        plane.w -= e.chip_depth * (0.25 + 0.75 * chance(own, 4));
        return true;
    }
    float3 sum = a.xyz + b.xyz;
    float size = length(sum), across = distance(a.xyz, b.xyz) * 0.5;
    // two faces that are nearly one, as round a corbel, have no edge; and a knife has none to take off
    if (across < 0.25 || size < 0.2) return false;
    float2 wide = e.bevel * (0.65 + 0.85 * float2(chance(own, 1), chance(own, 2)));
    float3 at = c.at * half_size, along = c.along * half_size;
    float half_length = max(length(along), 1e-6);
    // an edge may be shorter than the body: beyond its ends the plane must not run into the faces
    float most = 0.5 * e.bevel / length(half_size);
    float lean = clamp(0.5 * across * (wide.y - wide.x) / half_length, -most, most);
    float3 n = sum / size + along / half_length * lean;
    float deep = 0.5 * across * (wide.x + wide.y);
    plane = float4(n, dot(n, at) - deep) / length(n);
    return true;
}

bool cutOf(ShapeRest shape, uint i, float3 half_size, uint seed, Edges e, out float4 plane)
{
    ShapeCut c = shape_cuts[shape.first_cut + i];
    plane = float4(0.0);
    if (!isCut(c, i, seed, e)) return false;
    float4 a = faceOf(shape, c.faces & 255, half_size), b = faceOf(shape, c.faces >> 8 & 255, half_size), d = float4(0.0);
    if (c.faces >> 16 != 255) d = faceOf(shape, c.faces >> 16, half_size);
    return cutBetween(a, b, d, c, i, half_size, seed, e, plane);
}

// The part of a ray that lies in a body.
struct Clip
{
    float enter;         // below 0: the ray starts behind the way in
    float leave;
    float3 in_normal;
    float3 out_normal;
    float3 from;
    float3 way;
    float near;          // metres from a face within which a start lies on it
    bool inside;         // the start is known to be in the body, whatever rounding says
};

Clip startClip(float3 from, float3 way, float near)
{
    Clip c = { -1e30, 1e30, float3(0.0), float3(0.0), from, way, near, false };
    return c;
}

// Cuts off what lies in front of a plane. A start on the face counts as before the body when the ray goes in and as
// behind it when it goes out, so of two bodies that touch neither border is lost.
void clipBy(inout Clip c, float4 plane)
{
    float ahead = dot(plane.xyz, c.from) - plane.w, speed = dot(plane.xyz, c.way);
    // a start a hair in front of the face still has that hair to go before it comes in
    if (ahead <= 0.0 ? ahead >= -c.near : speed >= 0.0 && ahead <= c.near) ahead = 0.0;
    if (abs(speed) < 1e-7)
    {
        if (ahead >= 0.0 && !c.inside) c.leave = -1e30;
        return;
    }
    float t = -ahead / speed;
    if (speed < 0.0)
    {
        if (t > c.enter) { c.enter = t; c.in_normal = plane.xyz; }
    }
    else if (t < c.leave) { c.leave = t; c.out_normal = plane.xyz; }
}

bool misses(Clip c) { return !c.inside && (c.leave <= 0.0 || c.enter >= c.leave); }

// How far a start or a hit may lie beside the true face by the rounding of 32 bits.
float roundingAt(float3 place, float travelled)
{
    float3 size = abs(place);
    return 1e-5 + 4e-7 * (max(size.x, max(size.y, size.z)) + travelled);
}

// The planes a march can come near to, so that it need not ask all of them at each step.
static const uint MOST_NEAR = 20, MOST_NICKS = 4;
static float4 near_planes[MOST_NEAR];
static float4 all_faces[32];
static float2 near_lines[MOST_NEAR]; // the same planes along the ray: distance at its start, and what a metre adds
static uint near_count;
static uint near_cut;                // one bit for each of them that is a cut face
static int cut_answers;              // the cut face that gave the last distance of a march, or -1: the stone did
static float body_inset;             // how far the relief is set into the planes
static float4 nicks[MOST_NICKS];     // edges that break: the plane through the edge that faces outward
static uint nick_count;

// Takes from a body with this distance what is broken from its edges. `point` as for `stone`.
float withNicks(float d, float3 p, float3 point, Stone s)
{
    for (uint k = 0; k < nick_count; k++)
    {
        // as `block_shape` in rendom-shading does it for boxes: a break comes and goes along the edge
        float edge = dot(nicks[k].xyz, p) - nicks[k].w;
        if (edge + s.chip_depth * 1.7 <= d) continue;
        float where = smoothstep(-0.05, 0.45, smooth_noise(point / s.chip_size, 301).height), none;
        if (where <= 0.0 || edge + s.chip_depth * where * 1.7 <= d) continue;
        float cut = where * (1.0 + 0.35 * facets(point, s.chip_size * 0.45, 14.0, 0.0, 0.0, 311, none).height);
        d = max(d, edge + s.chip_depth * cut);
    }
    return d;
}

// Metres to the body, without the relief of its stone and without its cut faces; negative inside.
float bodyDistance(float3 p, float3 point, Stone s)
{
    float d = -1e9;
    for (uint i = 0; i < near_count; i++) if ((near_cut >> i & 1) == 0) d = max(d, dot(near_planes[i].xyz, p) - near_planes[i].w);
    return withNicks(d, p, point, s);
}

// The same at a place `t` along the ray for which the planes were gathered.
float bodyDistanceOnRay(float t, float3 p, float3 point, Stone s)
{
    float d = -1e9;
    for (uint i = 0; i < near_count; i++) if ((near_cut >> i & 1) == 0) d = max(d, near_lines[i].x + near_lines[i].y * t);
    return withNicks(d, p, point, s);
}

// Cuts the stone, relief and all, by the cut faces. `d`: metres to the stone.
float withCuts(float d, float t)
{
    cut_answers = -1;
    for (uint left = near_cut; left != 0; left &= left - 1)
    {
        uint i = firstbitlow(left);
        float own = near_lines[i].x + near_lines[i].y * t;
        if (own > d) { d = own; cut_answers = int(i); }
    }
    return d;
}

float3 bodyNormal(float3 p, float3 point, float pixel, Stone s)
{
    if (cut_answers >= 0) return near_planes[cut_answers].xyz;
    float e = max(0.0004, 0.5 * pixel), d = -1e9;
    uint face = 0;
    for (uint i = 0; i < near_count; i++)
    {
        if ((near_cut >> i & 1) != 0) continue;
        float own = dot(near_planes[i].xyz, p) - near_planes[i].w;
        if (own > d) { d = own; face = i; }
    }
    // where nothing is broken off, the nearest plane is the answer
    bool whole = true;
    for (uint k = 0; k < nick_count; k++) whole = whole && dot(nicks[k].xyz, p) - nicks[k].w + s.chip_depth * 1.7 + 2.0 * e <= d;
    if (whole && near_count > 0) return near_planes[face].xyz;
    static const float3 WAYS[4] = { float3(1, -1, -1), float3(-1, -1, 1), float3(-1, 1, -1), float3(1, 1, 1) };
    float3 n = float3(0.0);
    for (uint i = 0; i < 4; i++) n += WAYS[i] * bodyDistance(p + WAYS[i] * e, point + WAYS[i] * e, s);
    return normalize(n);
}
