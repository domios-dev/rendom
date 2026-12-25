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
};

// An edge (two faces) or a corner (three) that the seed may take off.
struct ShapeCut
{
    uint faces;          // three numbers of 8 bits; the third is 255 for an edge
    float3 at;           // middle of the edge, in the box from -1 to 1
    float3 along;        // from there to one end
    uint unused;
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

float edgeChance(uint seed, uint cut, uint which) { return randomUnit(randomOfElement(seed, 5000 + 8 * cut + which)); }

// The plane that takes off an edge or a corner. False: nothing is taken off here.
//
// The width of a bevel differs from edge to edge and from one end of an edge to the other. A corner is broken off a
// few pieces only. Nothing is ever added, so the body stays inside its faces.
bool cutOf(ShapeRest shape, uint i, float3 half_size, uint seed, Edges e, out float4 plane)
{
    ShapeCut c = shape_cuts[shape.first_cut + i];
    plane = float4(0.0);
    bool corner = c.faces >> 16 != 255;
    if (corner ? edgeChance(seed, i, 0) >= 0.7 * e.chip_share || e.chip_depth <= 0.0 : e.bevel <= 0.0) return false;
    float4 a = faceOf(shape, c.faces & 255, half_size), b = faceOf(shape, c.faces >> 8 & 255, half_size);
    if (corner)
    {
        // a break leans to one of the faces, but never out of the cone between them
        float3 w = 0.55 + 0.9 * float3(edgeChance(seed, i, 1), edgeChance(seed, i, 2), edgeChance(seed, i, 3));
        float4 sum = w.x * a + w.y * b + w.z * faceOf(shape, c.faces >> 16, half_size);
        float size = length(sum.xyz);
        if (size < 0.2) return false;
        plane = sum / size;
        plane.w -= e.chip_depth * (0.25 + 0.75 * edgeChance(seed, i, 4));
        return true;
    }
    float3 sum = a.xyz + b.xyz;
    float size = length(sum), across = distance(a.xyz, b.xyz) * 0.5;
    // two faces that are nearly one, as round a corbel, have no edge; and a knife has none to take off
    if (across < 0.25 || size < 0.2) return false;
    float2 wide = e.bevel * (0.65 + 0.85 * float2(edgeChance(seed, i, 1), edgeChance(seed, i, 2)));
    float3 at = c.at * half_size, along = c.along * half_size;
    float half_length = max(length(along), 1e-6);
    float lean = clamp(0.5 * across * (wide.y - wide.x) / half_length, -0.1, 0.1);
    float3 n = sum / size + along / half_length * lean;
    float deep = 0.5 * across * (wide.x + wide.y);
    float scale = 1.0 / length(n);
    plane = float4(n, dot(n, at) - deep) * scale;
    return true;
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
static uint near_count;
static float4 nicks[MOST_NICKS];     // edges that break: the plane through the edge that faces outward
static uint nick_count;

// Metres to the body, without the relief of its stone; negative inside. `point` as for `stone`.
float bodyDistance(float3 p, float3 point, Stone s)
{
    float d = -1e9;
    for (uint i = 0; i < near_count; i++) d = max(d, dot(near_planes[i].xyz, p) - near_planes[i].w);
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

float3 bodyNormal(float3 p, float3 point, float pixel, Stone s)
{
    float e = max(0.0004, 0.5 * pixel);
    static const float3 WAYS[4] = { float3(1, -1, -1), float3(-1, -1, 1), float3(-1, 1, -1), float3(1, 1, 1) };
    float3 n = float3(0.0);
    for (uint i = 0; i < 4; i++) n += WAYS[i] * bodyDistance(p + WAYS[i] * e, point + WAYS[i] * e, s);
    return normalize(n);
}
